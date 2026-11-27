#!/usr/bin/env python3
"""
fulcrum chat: Interactive Web Chat & Real-Time Telemetry Server
Spins up a local web server to chat with open-weight models deployed on GCP
(Vertex AI Endpoints or Compute Engine vLLM instances) while managing Google Cloud
IAM tokens and displaying live inference statistics (TTFT, tokens/sec throughput).
"""

import argparse
import html
import json
import os
import re
import secrets
import socket
import socketserver
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Set, Tuple

# Import local state database utilities
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import db  # noqa: E402


class TokenManager:
    """
    Manages Google Cloud IAM OAuth2 access tokens.
    Caches tokens with thread-safe locking and handles automatic refresh.
    """

    def __init__(self, ttl_seconds: int = 3000):
        self._lock = threading.Lock()
        self._token: Optional[str] = None
        self._cached_at: float = 0.0
        self._ttl = ttl_seconds

    def get_token(self, force_refresh: bool = False) -> Optional[str]:
        """Retrieves a cached token or requests a fresh token from gcloud."""
        env_token = os.environ.get("GCP_TOKEN") or os.environ.get("BEARER_TOKEN")
        if env_token:
            return env_token

        with self._lock:
            now = time.time()
            if not force_refresh and self._token and (now - self._cached_at < self._ttl):
                return self._token

            try:
                gcloud_env = os.environ.copy()
                metrics_env = gcloud_env.get("CLOUDSDK_METRICS_ENVIRONMENT", "")
                if "datacloud.antigravity" not in metrics_env.split():
                    gcloud_env["CLOUDSDK_METRICS_ENVIRONMENT"] = (
                        f"{metrics_env} datacloud.antigravity".strip()
                    )
                output = subprocess.check_output(
                    ["gcloud", "auth", "print-access-token"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                    env=gcloud_env,
                ).strip()
                if output:
                    self._token = output
                    self._cached_at = now
                    return self._token
            except Exception:
                pass
            return self._token


TOKEN_MANAGER = TokenManager()
_STREAM_CAPABILITY_LOCK = threading.Lock()
_NO_STREAM_RAW_PREDICT_URLS: Set[str] = set()


def resolve_deployment_target(
    identifier: Optional[str] = None,
    endpoint: Optional[str] = None,
    model: Optional[str] = None,
) -> Tuple[str, str, Optional[str], Optional[Dict[str, Any]]]:
    """
    Resolves target URL, model name, and metadata for chat inference.
    Supports deployment IDs from deployments.json as well as direct endpoints.
    """
    dep = None
    if identifier:
        dep = db.get_deployment(identifier)

    if not dep and not identifier and not endpoint:
        # Prefer a live RUNNING/ACTIVE deployment before falling back to most recent entry
        all_deps = db.load_deployments()
        if all_deps:
            dep = next(
                (d for d in all_deps if str(d.get("status", "")).upper() in ("RUNNING", "ACTIVE")),
                all_deps[0],
            )

    if dep:
        model_name = dep.get("model") or model or "Unknown Model"
        platform = dep.get("platform", "vertex")
        if platform == "vertex":
            proj = dep.get("project") or db.detect_gcp_project() or "unknown"
            reg = dep.get("region", "us-central1")
            endpoint_name = dep.get("endpoint_numeric_id") or dep.get("endpoint_name") or dep.get("id")
            endpoint_name = dep.get("endpoint_id") or dep.get("endpoint_numeric_id") or dep.get("endpoint_name") or dep.get("id")
            target_url = f"https://{reg}-aiplatform.googleapis.com/v1/projects/{proj}/locations/{reg}/endpoints/{endpoint_name}:rawPredict"
        else:
            ip = dep.get("ip") or "127.0.0.1"
            ip = dep.get("ip_address") or dep.get("ip") or "127.0.0.1"
            port = dep.get("port", 8000)
            target_url = f"http://{ip}:{port}/v1/chat/completions"
        return target_url, model_name, dep.get("id"), dep

    if not endpoint:
        # Fallback to local default if no deployment is found
        return "http://127.0.0.1:8000/v1/chat/completions", model or "local-model", None, None

    model_name = model or "custom-model"
    if "aiplatform.googleapis.com" in endpoint:
        target_url = endpoint if endpoint.endswith(":rawPredict") else f"{endpoint.rstrip('/')}:rawPredict"
    elif endpoint.startswith("http://") or endpoint.startswith("https://"):
        target_url = endpoint if endpoint.endswith("/chat/completions") else f"{endpoint.rstrip('/')}/chat/completions"
    else:
        target_url = f"http://{endpoint}:8000/v1/chat/completions"

    return target_url, model_name, None, None


def simulate_mock_stream(prompt: str, max_tokens: int = 150):
    """
    Yields synthetic SSE streaming chunks with realistic timing for mock testing.
    """
    sample_response = (
        f"This is a simulated streaming response from the /fulcrum chat engine. "
        f"I received your prompt: \"{prompt[:60]}...\". "
        f"The deployment pipeline is operating efficiently with chunked prefill and "
        f"optimized memory bandwidth allocations on Google Cloud hardware."
    )
    words = sample_response.split(" ")
    time.sleep(0.02)  # Simulate initial TTFT prefill delay

    yield {"type": "token", "content": words[0]}
    for word in words[1:]:
        time.sleep(0.005)  # Simulate decode inter-token latency
        yield {"type": "token", "content": " " + word}


# =============================================================================
# Modern Single-Page Chat Frontend (HTML, CSS, JavaScript)
# =============================================================================
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en-GB">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>/fulcrum chat - Model Serving Interface</title>
  <style nonce="__CSP_NONCE__">
    :root {
      --bg-primary: #0f141c;
      --bg-secondary: #18202c;
      --bg-card: #1f2a3a;
      --bg-input: #131a24;
      --border-color: #2b394e;
      --text-main: #f0f4f8;
      --text-muted: #94a3b8;
      --accent-blue: #3b82f6;
      --accent-cyan: #06b6d4;
      --accent-emerald: #10b981;
      --accent-amber: #f59e0b;
      --accent-rose: #f43f5e;
      --bubble-user: #1e3a5f;
      --bubble-bot: #1c2636;
      --font-stack: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      --code-font: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    [hidden] { display: none !important; }

    .visually-hidden:where(:not(:focus-within, :active)) {
      position: absolute !important;
      clip-path: inset(50%) !important;
      overflow: hidden !important;
      width: 1px !important;
      height: 1px !important;
      margin: -1px !important;
      padding: 0 !important;
      border: 0 !important;
      white-space: nowrap !important;
    }

    :where(button, select, input, textarea, summary):focus-visible {
      outline: 2px solid var(--accent-cyan);
      outline-offset: 2px;
    }

    body {
      background-color: var(--bg-primary);
      color: var(--text-main);
      font-family: var(--font-stack);
      height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }

    header {
      background: var(--bg-secondary);
      border-bottom: 1px solid var(--border-color);
      padding: 0.75rem 1.5rem;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 1rem;
      flex-shrink: 0;
      z-index: 10;
    }
    .brand-group {
      display: flex;
      align-items: center;
      gap: 0.75rem;
    }
    .brand-logo {
      font-size: 1.25rem;
      font-weight: 700;
      letter-spacing: -0.025em;
      color: var(--accent-cyan);
      display: flex;
      align-items: center;
      gap: 0.35rem;
    }
    .brand-badge {
      background: rgba(59, 130, 246, 0.15);
      color: var(--accent-blue);
      border: 1px solid rgba(59, 130, 246, 0.3);
      padding: 0.15rem 0.5rem;
      border-radius: 9999px;
      font-size: 0.75rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    .controls-group {
      display: flex;
      align-items: center;
      gap: 0.75rem;
      flex-wrap: wrap;
    }
    .control-label {
      font-size: 0.8rem;
      color: var(--text-muted);
    }
    select, input[type="text"] {
      background: var(--bg-input);
      color: var(--text-main);
      border: 1px solid var(--border-color);
      border-radius: 6px;
      padding: 0.45rem 0.75rem;
      font-size: 0.85rem;
      transition: border-color 0.15s ease;
    }
    select:focus-visible, input[type="text"]:focus-visible {
      border-color: var(--accent-blue);
    }
    .status-pill {
      display: flex;
      align-items: center;
      gap: 0.4rem;
      background: rgba(16, 185, 129, 0.12);
      color: var(--accent-emerald);
      border: 1px solid rgba(16, 185, 129, 0.25);
      padding: 0.25rem 0.65rem;
      border-radius: 9999px;
      font-size: 0.78rem;
      font-weight: 500;
    }
    .status-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background-color: var(--accent-emerald);
      box-shadow: 0 0 8px var(--accent-emerald);
    }
    .token-active {
      color: var(--accent-emerald);
    }

    main {
      flex: 1;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      position: relative;
    }
    #chat-history {
      flex: 1;
      overflow-y: auto;
      padding: 1.5rem;
      display: flex;
      flex-direction: column;
      gap: 1.25rem;
      scroll-behavior: smooth;
    }
    .message-row {
      display: flex;
      gap: 0.75rem;
      max-width: 860px;
      width: 100%;
      margin: 0 auto;
    }
    .message-row.user {
      justify-content: flex-end;
    }
    .avatar {
      width: 32px;
      height: 32px;
      border-radius: 50%;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 0.85rem;
      font-weight: bold;
      flex-shrink: 0;
    }
    .avatar.user {
      background: #2563eb;
      color: white;
    }
    .avatar.bot {
      background: #0284c7;
      color: white;
    }
    .bubble {
      padding: 0.85rem 1.15rem;
      border-radius: 10px;
      line-height: 1.55;
      font-size: 0.92rem;
      position: relative;
      word-break: break-word;
      box-shadow: 0 1px 3px rgba(0, 0, 0, 0.2);
    }
    .bubble.user {
      background-color: var(--bubble-user);
      border-bottom-right-radius: 2px;
      white-space: pre-wrap;
    }
    .bubble.bot {
      background-color: var(--bubble-bot);
      border: 1px solid var(--border-color);
      border-bottom-left-radius: 2px;
      flex: 1;
      min-width: 0;
    }
    .answer-body {
      color: var(--text-main);
      min-height: 1.4em;
    }
    .answer-text {
      white-space: pre-wrap;
      color: var(--text-main);
    }
    .answer-note {
      white-space: pre-wrap;
      color: var(--accent-amber);
      font-size: 0.84rem;
    }

    /* Collapsible Reasoning Disclosure */
    .reasoning-details {
      margin-bottom: 0.75rem;
      background: rgba(15, 20, 28, 0.55);
      border: 1px solid var(--border-color);
      border-radius: 8px;
      font-size: 0.83rem;
      color: var(--text-muted);
    }
    .reasoning-details > summary {
      list-style: none;
      display: flex;
      align-items: center;
      gap: 0.5ch;
      padding: 0.45rem 0.75rem;
      cursor: pointer;
      font-weight: 600;
      color: var(--accent-cyan);
      user-select: none;
    }
    .reasoning-details > summary::-webkit-details-marker {
      display: none;
    }
    .reasoning-details > summary::before {
      content: "";
      inline-size: 1em;
      block-size: 1em;
      flex-shrink: 0;
      background-color: currentColor;
      mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath fill='black' d='M4.22 6.22a.75.75 0 0 1 1.06 0L8 8.94l2.72-2.72a.75.75 0 1 1 1.06 1.06l-3.25 3.25a.75.75 0 0 1-1.06 0L4.22 7.28a.75.75 0 0 1 0-1.06Z'/%3E%3C/svg%3E") no-repeat center / contain;
      rotate: -90deg;
    }
    .reasoning-details > summary:dir(rtl)::before {
      rotate: 90deg;
    }
    .reasoning-details[open] > summary::before {
      rotate: 0deg;
    }
    .reasoning-details::details-content {
      interpolate-size: allow-keywords;
      overflow: clip;
      contain: layout;
    }
    .reasoning-details:not([open])::details-content {
      block-size: 0;
    }
    @media (prefers-reduced-motion: no-preference) {
      .reasoning-details > summary::before {
        transition: rotate 0.2s;
      }
      .reasoning-details::details-content {
        transition: block-size, content-visibility, display;
        transition-duration: 0.2s;
        transition-timing-function: ease-in-out;
        transition-behavior: allow-discrete;
      }
    }
    .reasoning-body {
      padding: 0.55rem 0.75rem 0.7rem;
      border-top: 1px solid rgba(255, 255, 255, 0.06);
      white-space: pre-wrap;
      font-family: var(--code-font);
      font-size: 0.79rem;
      line-height: 1.5;
      max-height: 240px;
      overflow-y: auto;
      color: var(--text-muted);
    }

    /* Live Inference Stats HUD Bar */
    .stats-hud {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.6rem 1rem;
      margin-top: 0.75rem;
      padding-top: 0.55rem;
      border-top: 1px solid rgba(255, 255, 255, 0.08);
      font-size: 0.75rem;
      color: var(--text-muted);
      font-family: var(--code-font);
    }
    .hud-stat {
      display: flex;
      align-items: center;
      gap: 0.3rem;
    }
    .hud-stat strong {
      color: var(--accent-cyan);
      font-weight: 600;
    }
    .hud-stat.tps strong {
      color: var(--accent-emerald);
    }
    .hud-stat.ttft strong {
      color: var(--accent-amber);
    }

    .typing-cursor {
      display: inline-block;
      width: 6px;
      height: 14px;
      background-color: var(--accent-cyan);
      margin-left: 2px;
      vertical-align: middle;
      animation: blink 0.9s infinite;
    }
    @keyframes blink {
      0%, 100% { opacity: 1; }
      50% { opacity: 0; }
    }

    footer {
      background: var(--bg-secondary);
      border-top: 1px solid var(--border-color);
      padding: 1rem 1.5rem;
      flex-shrink: 0;
    }
    .input-container {
      max-width: 860px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 0.5rem;
    }
    .input-box-row {
      display: flex;
      gap: 0.75rem;
      align-items: flex-end;
    }
    textarea {
      flex: 1;
      field-sizing: content;
      height: auto;
      width: 100%;
      min-block-size: 3rem;
      max-block-size: 10rem;
      background: var(--bg-input);
      color: var(--text-main);
      border: 1px solid var(--border-color);
      border-radius: 8px;
      padding: 0.75rem 1rem;
      font-size: 0.92rem;
      font-family: var(--font-stack);
      resize: none;
      line-height: 1.4;
      transition: border-color 0.15s ease;
    }
    textarea:focus-visible {
      border-color: var(--accent-blue);
    }
    .send-btn {
      background: var(--accent-blue);
      color: white;
      border: none;
      border-radius: 8px;
      padding: 0 1.25rem;
      min-block-size: 3rem;
      font-weight: 600;
      font-size: 0.88rem;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 0.4rem;
      transition: background-color 0.15s ease;
      flex-shrink: 0;
    }
    .send-btn:hover:not(:disabled) {
      background-color: #2563eb;
    }
    .send-btn:disabled {
      background-color: var(--border-color);
      cursor: not-allowed;
      opacity: 0.6;
    }
    .stop-btn {
      background: var(--accent-rose);
      color: white;
      border: none;
      border-radius: 8px;
      padding: 0 1rem;
      min-block-size: 3rem;
      font-weight: 600;
      font-size: 0.85rem;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 0.4rem;
      flex-shrink: 0;
    }

    .options-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 0.78rem;
      color: var(--text-muted);
    }
    .param-group {
      display: flex;
      align-items: center;
      gap: 0.75rem;
    }
    .param-item {
      display: flex;
      align-items: center;
      gap: 0.35rem;
    }
    .param-item input[type="number"] {
      width: 66px;
      background: var(--bg-input);
      color: var(--text-main);
      border: 1px solid var(--border-color);
      border-radius: 4px;
      padding: 0.15rem 0.35rem;
      font-size: 0.75rem;
      text-align: center;
    }
  </style>
</head>
<body>
  <header>
    <div class="brand-group">
      <h1 class="brand-logo"><span aria-hidden="true">⚖️</span> /fulcrum chat</h1>
      <div class="brand-badge">Open Weights</div>
    </div>
    <div class="controls-group">
      <label for="deployment-select" class="control-label">Deployment:</label>
      <select id="deployment-select">
        <option value="">Loading deployments...</option>
      </select>
      <div class="status-pill" id="status-pill">
        <div class="status-dot" aria-hidden="true"></div>
        <span id="status-text">Ready</span>
      </div>
    </div>
  </header>

  <main>
    <div id="chat-history">
      <div class="message-row">
        <div class="avatar bot" aria-hidden="true">⚡</div>
        <div class="bubble bot">
          Welcome to <strong>/fulcrum chat</strong>! Concurrency, chunked prefill, and hardware telemetry are ready.
          Select your deployment target above and begin conversing with your self-hosted model.
        </div>
      </div>
    </div>
  </main>

  <footer>
    <div class="input-container">
      <form id="chat-form" class="input-box-row">
        <label for="prompt-input" class="visually-hidden">Prompt message</label>
        <textarea id="prompt-input" rows="1" placeholder="Type your prompt... (Press Enter to send, Shift+Enter for newline)"></textarea>
        <button type="submit" id="send-button" class="send-btn">Send ↵</button>
        <button type="button" id="stop-button" class="stop-btn" hidden>Stop ⏹</button>
      </form>
      <div class="options-bar">
        <div class="param-group">
          <div class="param-item">
            <label for="param-temp">Temp:</label>
            <input type="number" id="param-temp" min="0.0" max="2.0" step="0.1" value="0.7">
          </div>
          <div class="param-item">
            <label for="param-max-tokens">Max Tokens:</label>
            <input type="number" id="param-max-tokens" min="16" max="8192" step="64" value="2048">
          </div>
        </div>
        <div>Managed GCP IAM Token: <span class="token-active">Active</span></div>
      </div>
    </div>
  </footer>

  <script nonce="__CSP_NONCE__">
    let activeAbortController = null;
    let chatMessages = [];

    async function loadDeployments(preserveSelection = false) {
      try {
        const [depResp, statusResp] = await Promise.all([
          fetch('/api/deployments'),
          fetch('/api/status')
        ]);
        const data = await depResp.json();
        const statusData = await statusResp.json();
        const sel = document.getElementById('deployment-select');
        const previousVal = preserveSelection ? sel.value : null;
        sel.replaceChildren();
        if (data.deployments && data.deployments.length > 0) {
          data.deployments.forEach((d) => {
            const opt = document.createElement('option');
            opt.value = d.id;
            opt.dataset.model = d.model || '';
            const hw = (d.accelerator || d.platform || 'vertex').toUpperCase();
            const st = (d.status || 'UNKNOWN').toUpperCase();
            opt.textContent = `${d.id} (${d.model || 'model'}) [${hw} · ${st}]`;
            sel.appendChild(opt);
          });
          const runningDep = data.deployments.find((d) =>
            ['RUNNING', 'ACTIVE'].includes((d.status || '').toUpperCase())
          );
          const preferred = previousVal || statusData.default_deployment_id || (runningDep && runningDep.id);
          if (preferred && Array.from(sel.options).some((o) => o.value === preferred)) {
            sel.value = preferred;
          }
        } else {
          const opt = document.createElement('option');
          opt.value = '';
          opt.dataset.model = statusData.default_model || '';
          opt.textContent = 'Default Endpoint';
          sel.appendChild(opt);
        }
      } catch (_err) {
        console.error('Failed to load deployments');
      }
    }
    document.getElementById('deployment-select').addEventListener('focus', () => loadDeployments(true));

    const promptInput = document.getElementById('prompt-input');
    const chatForm = document.getElementById('chat-form');

    promptInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        if (e.isComposing || e.keyCode === 229) {
          return;
        }
        chatForm.requestSubmit();
      }
    });

    chatForm.addEventListener('submit', (e) => {
      e.preventDefault();
      sendMessage();
    });

    document.getElementById('stop-button').addEventListener('click', () => {
      if (activeAbortController) {
        activeAbortController.abort();
      }
    });

    function createHudStat(variantClass, labelText, initialValue) {
      const stat = document.createElement('div');
      stat.className = variantClass ? `hud-stat ${variantClass}` : 'hud-stat';
      stat.appendChild(document.createTextNode(labelText));
      const strong = document.createElement('strong');
      strong.textContent = initialValue;
      stat.appendChild(strong);
      return { stat, strong };
    }

    function appendUserMessage(text) {
      const history = document.getElementById('chat-history');
      const row = document.createElement('div');
      row.className = 'message-row user';

      const bubble = document.createElement('div');
      bubble.className = 'bubble user';
      bubble.textContent = text;

      const avatar = document.createElement('div');
      avatar.className = 'avatar user';
      avatar.setAttribute('aria-hidden', 'true');
      avatar.textContent = '👤';

      row.appendChild(bubble);
      row.appendChild(avatar);
      history.appendChild(row);
      history.scrollTop = history.scrollHeight;
    }

    function createBotMessageElements() {
      const history = document.getElementById('chat-history');
      const row = document.createElement('div');
      row.className = 'message-row bot';

      const avatar = document.createElement('div');
      avatar.className = 'avatar bot';
      avatar.setAttribute('aria-hidden', 'true');
      avatar.textContent = '⚡';

      const bubble = document.createElement('div');
      bubble.className = 'bubble bot';

      const reasoningDetails = document.createElement('details');
      reasoningDetails.className = 'reasoning-details';
      reasoningDetails.hidden = true;

      const reasoningSummary = document.createElement('summary');
      const reasoningLabel = document.createElement('span');
      reasoningLabel.textContent = 'Reasoning / Thinking Process';
      reasoningSummary.appendChild(reasoningLabel);

      const reasoningBody = document.createElement('div');
      reasoningBody.className = 'reasoning-body';

      reasoningDetails.appendChild(reasoningSummary);
      reasoningDetails.appendChild(reasoningBody);

      const answerBody = document.createElement('div');
      answerBody.className = 'answer-body';

      const answerText = document.createElement('span');
      answerText.className = 'answer-text';

      const answerNote = document.createElement('span');
      answerNote.className = 'answer-note';
      answerNote.hidden = true;

      const cursor = document.createElement('span');
      cursor.className = 'typing-cursor';
      cursor.setAttribute('aria-hidden', 'true');

      answerBody.appendChild(answerText);
      answerBody.appendChild(answerNote);
      answerBody.appendChild(cursor);

      const hud = document.createElement('div');
      hud.className = 'stats-hud';
      const ttftStat = createHudStat('ttft', '⏱️ TTFT: ', '--');
      const tpsStat = createHudStat('tps', '⚡ Throughput: ', '-- tok/s');
      const tokensStat = createHudStat('tokens', '🔢 Tokens: ', '0');
      const totalStat = createHudStat('total', '🕒 Time: ', '0.00s');
      hud.appendChild(ttftStat.stat);
      hud.appendChild(tpsStat.stat);
      hud.appendChild(tokensStat.stat);
      hud.appendChild(totalStat.stat);

      bubble.appendChild(reasoningDetails);
      bubble.appendChild(answerBody);
      bubble.appendChild(hud);

      row.appendChild(avatar);
      row.appendChild(bubble);
      history.appendChild(row);
      history.scrollTop = history.scrollHeight;

      return {
        reasoningDetails,
        reasoningSummary,
        reasoningLabel,
        reasoningBody,
        answerText,
        answerNote,
        cursor,
        hud,
        ttftStrong: ttftStat.strong,
        tpsStrong: tpsStat.strong,
        tokensStrong: tokensStat.strong,
        totalStrong: totalStat.strong
      };
    }

    // Separates reasoning tokens from visible reply across explicit reasoning_content,
    // explicit <think>...</think> blocks, and Qwen3/R1 implicit-prefill ...</think> streams.
    function splitReasoningAndAnswer(explicitReasoning, rawContent, streamFinished, finishReason, isImplicitThinkingModel) {
      let reasoning = explicitReasoning || '';
      let content = rawContent || '';
      let thinkingActive = false;

      const trimmedStart = content.trimStart();
      const closeIdx = content.indexOf('</think>');

      if (trimmedStart.startsWith('<think>')) {
        const openIdx = content.indexOf('<think>');
        if (closeIdx !== -1 && closeIdx > openIdx) {
          const extracted = content.slice(openIdx + 7, closeIdx).trim();
          reasoning = reasoning ? `${reasoning}\n${extracted}` : extracted;
          content = content.slice(closeIdx + 8).replace(/^\s+/, '');
        } else {
          const extracted = content.slice(openIdx + 7).trimStart();
          reasoning = reasoning ? `${reasoning}\n${extracted}` : extracted;
          content = '';
          thinkingActive = !streamFinished;
        }
      } else if (closeIdx !== -1) {
        const extracted = content.slice(0, closeIdx).trim();
        reasoning = reasoning ? `${reasoning}\n${extracted}` : extracted;
        content = content.slice(closeIdx + 8).replace(/^\s+/, '');
      } else if (!explicitReasoning && isImplicitThinkingModel && content.length > 0) {
        if (!streamFinished) {
          reasoning = content;
          content = '';
          thinkingActive = true;
        } else if (finishReason === 'length') {
          reasoning = content.trim();
          content = '';
        }
      }

      if (explicitReasoning && !content && !streamFinished) {
        thinkingActive = true;
      }

      return { reasoning, content, thinkingActive };
    }

    async function sendMessage() {
      if (activeAbortController) return;
      const text = promptInput.value.trim();
      if (!text) return;

      promptInput.value = '';

      appendUserMessage(text);
      chatMessages.push({ role: 'user', content: text });

      const ui = createBotMessageElements();
      let userToggledReasoning = false;

      ui.reasoningSummary.addEventListener('click', () => {
        userToggledReasoning = true;
      });

      function setReasoningOpen(shouldOpen) {
        if (ui.reasoningDetails.open !== shouldOpen) {
          ui.reasoningDetails.open = shouldOpen;
        }
      }

      const sendBtn = document.getElementById('send-button');
      const stopBtn = document.getElementById('stop-button');
      sendBtn.hidden = true;
      stopBtn.hidden = false;

      const depSelect = document.getElementById('deployment-select');
      const selectedOpt = depSelect.selectedOptions[0];
      const selectedModel = (selectedOpt && selectedOpt.dataset.model) || '';
      const isImplicitThinkingModel = /(?:qwen3|qwq|deepseek-r1)/i.test(selectedModel);

      const tempVal = parseFloat(document.getElementById('param-temp').value) || 0.7;
      const maxTokensVal = parseInt(document.getElementById('param-max-tokens').value, 10) || 2048;

      activeAbortController = new AbortController();

      let explicitReasoning = '';
      let rawContent = '';
      let finishReason = null;
      let streamFinished = false;
      let hadError = false;

      function renderBotState(isFinal) {
        const parsed = splitReasoningAndAnswer(
          explicitReasoning,
          rawContent,
          isFinal,
          finishReason,
          isImplicitThinkingModel
        );

        if (parsed.reasoning) {
          ui.reasoningDetails.hidden = false;
          ui.reasoningBody.textContent = parsed.reasoning;
          ui.reasoningLabel.textContent = parsed.thinkingActive
            ? 'Thinking…'
            : 'Reasoning / Thinking Process';
          if (!userToggledReasoning) {
            setReasoningOpen(parsed.thinkingActive || (isFinal && !parsed.content));
          }
        } else {
          ui.reasoningDetails.hidden = true;
        }

        ui.answerText.textContent = parsed.content;

        if (isFinal && !hadError && !parsed.content && parsed.reasoning) {
          ui.answerNote.hidden = false;
          ui.answerNote.textContent =
            '[Token limit reached during reasoning before the final answer began. Expand Reasoning above or increase Max Tokens.]';
        } else {
          ui.answerNote.hidden = true;
        }

        return parsed;
      }

      function processSseLine(line) {
        const trimmed = line.trim();
        if (!trimmed.startsWith('data: ')) return;
        const jsonStr = trimmed.slice(6);
        if (jsonStr === '[DONE]') {
          streamFinished = true;
          return;
        }

        try {
          const evt = JSON.parse(jsonStr);
          if (evt.type === 'reasoning') {
            explicitReasoning += evt.content || '';
            renderBotState(false);
          } else if (evt.type === 'token') {
            rawContent += evt.content || '';
            renderBotState(false);
          } else if (evt.type === 'stats') {
            ui.ttftStrong.textContent = evt.ttft_ms ? `${evt.ttft_ms.toFixed(1)} ms` : '--';
            ui.tpsStrong.textContent = `${evt.tps.toFixed(1)} tok/s`;
            ui.tokensStrong.textContent = String(evt.tokens);
            ui.totalStrong.textContent = `${evt.elapsed_s.toFixed(2)}s`;
          } else if (evt.type === 'done') {
            finishReason = evt.finish_reason || finishReason;
            ui.ttftStrong.textContent = `${evt.ttft_ms.toFixed(1)} ms`;
            ui.tpsStrong.textContent = `${evt.tps.toFixed(1)} tok/s`;
            ui.tokensStrong.textContent = `${evt.tokens} tok`;
            ui.totalStrong.textContent = `${(evt.total_ms / 1000).toFixed(2)}s`;
            if (evt.tpot_ms) {
              const tpotStat = createHudStat('tpot', '⏳ TPOT: ', `${evt.tpot_ms.toFixed(1)} ms`);
              ui.hud.appendChild(tpotStat.stat);
            }
            streamFinished = true;
          } else if (evt.type === 'error') {
            hadError = true;
            ui.answerText.textContent = `[Error: ${evt.message}]`;
            streamFinished = true;
          }
        } catch (_parseErr) {
          console.warn('Error parsing SSE chunk event');
        }
      }

      try {
        const response = await fetch('/api/chat/stream', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            messages: chatMessages,
            deployment_id: depSelect.value,
            temperature: tempVal,
            max_tokens: maxTokensVal
          }),
          signal: activeAbortController.signal
        });

        if (!response.ok) {
          throw new Error(`Server returned HTTP ${response.status}`);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let buffer = '';

        while (!streamFinished) {
          const { done, value } = await reader.read();
          if (done) {
            buffer += decoder.decode();
            if (buffer.trim()) {
              processSseLine(buffer);
            }
            break;
          }

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\n');
          buffer = lines.pop();

          for (const line of lines) {
            processSseLine(line);
          }

          const chatHist = document.getElementById('chat-history');
          chatHist.scrollTop = chatHist.scrollHeight;
        }

        const finalParsed = renderBotState(true);
        if (!hadError && (finalParsed.content || finalParsed.reasoning)) {
          chatMessages.push({
            role: 'assistant',
            content: finalParsed.content || finalParsed.reasoning
          });
        }
      } catch (err) {
        hadError = true;
        const partial = renderBotState(true);
        const suffix = err.name === 'AbortError'
          ? ' [Generation cancelled]'
          : ` [Error: ${err.message}]`;
        ui.answerText.textContent = (partial.content || '') + suffix;
      } finally {
        if (ui.cursor.parentNode) {
          ui.cursor.remove();
        }
        sendBtn.hidden = false;
        stopBtn.hidden = true;
        activeAbortController = null;
        const chatHist = document.getElementById('chat-history');
        chatHist.scrollTop = chatHist.scrollHeight;
      }
    }

    window.addEventListener('DOMContentLoaded', () => loadDeployments(false));
  </script>
</body>
</html>
"""


class ChatRequestHandler(BaseHTTPRequestHandler):
    """Handles HTTP requests for chat UI and SSE streaming proxy.

    TODO(security): Local loopback (127.0.0.1) developer tool; add user authentication,
    session management, and CSRF tokens before ever binding to a non-loopback interface.
    """

    server_context: Dict[str, Any] = {}

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress standard HTTP server access logs to keep terminal tidy."""
        pass

    def _send_security_headers(self, csp_nonce: Optional[str] = None) -> None:
        """Attaches standard browser security and isolation headers."""
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
        self.send_header(
            "Permissions-Policy",
            "camera=(), geolocation=(), microphone=(), focus-without-user-activation=()",
        )
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        if csp_nonce:
            csp = (
                f"default-src 'self'; "
                f"script-src 'nonce-{csp_nonce}' 'strict-dynamic' 'report-sample'; "
                f"style-src 'self' 'nonce-{csp_nonce}'; "
                f"img-src 'self' data:; "
                f"connect-src 'self'; "
                f"object-src 'none'; "
                f"base-uri 'none'; "
                f"frame-ancestors 'none'; "
                f"form-action 'self'"
            )
            self.send_header("Content-Security-Policy", csp)

        origin = self.headers.get("Origin")
        port = getattr(self.server, "server_port", 8080)
        allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
        if origin in allowed_origins:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")

    def do_GET(self) -> None:
        """Serves HTML SPA, deployments registry, and status endpoints."""
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ["/", "/index.html"]:
            nonce = secrets.token_urlsafe(16)
            rendered_html = HTML_PAGE.replace("__CSP_NONCE__", nonce)
            content = rendered_html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(content)))
            self._send_security_headers(csp_nonce=nonce)
            self.end_headers()
            self.wfile.write(content)
            return

        elif path == "/api/deployments":
            deployments = db.load_deployments()
            payload = json.dumps({"deployments": deployments}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self._send_security_headers()
            self.end_headers()
            self.wfile.write(payload)
            return

        elif path == "/api/status":
            ctx = self.server_context
            payload = json.dumps({
                "status": "online",
                "default_deployment_id": ctx.get("deployment_id"),
                "default_model": ctx.get("model"),
                "default_endpoint": ctx.get("endpoint"),
                "mock_mode": ctx.get("mock", False),
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self._send_security_headers()
            self.end_headers()
            self.wfile.write(payload)
            return

        elif path == "/favicon.ico":
            self.send_response(204)
            self._send_security_headers()
            self.end_headers()
            return

        else:
            self.send_error(404, "Endpoint Not Found")

    def do_POST(self) -> None:
        """Handles streaming chat completion requests via Server-Sent Events."""
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/chat/stream":
            self.send_error(404, "Endpoint Not Found")
            return

        content_len = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_len).decode("utf-8")
        try:
            req_data = json.loads(body)
        except Exception:
            self.send_error(400, "Malformed JSON payload")
            return

        messages = req_data.get("messages", [])
        dep_id = req_data.get("deployment_id")
        max_tokens = int(req_data.get("max_tokens", 2048))
        temperature = float(req_data.get("temperature", 0.7))

        # HTTP/1.0 SSE stream without Content-Length must close on completion so
        # BaseHTTPRequestHandler does not block the client reader waiting for keep-alive.
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self._send_security_headers()
        self.end_headers()
        self.close_connection = True

        mock_mode = self.server_context.get("mock", False)
        if mock_mode:
            last_prompt = messages[-1]["content"] if messages else "Hello"
            self._stream_mock_response(last_prompt, max_tokens)
            return

        target_url, model_name, _, _ = resolve_deployment_target(
            identifier=dep_id or self.server_context.get("deployment_id"),
            endpoint=self.server_context.get("endpoint"),
            model=self.server_context.get("model"),
        )

        headers = {
            "Content-Type": "application/json",
            "User-Agent": "fulcrum-chat/1.0",
        }

        if "aiplatform.googleapis.com" in target_url:
            token = TOKEN_MANAGER.get_token()
            if token:
                headers["Authorization"] = f"Bearer {token}"

        payload = {
            "model": model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }

        self._stream_remote_response(target_url, headers, payload)

    def _send_sse_event(self, event_data: Dict[str, Any]) -> None:
        """Writes an SSE chunk directly to the client connection."""
        chunk = f"data: {json.dumps(event_data)}\n\n".encode("utf-8")
        try:
            self.wfile.write(chunk)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _stream_mock_response(self, prompt: str, max_tokens: int) -> None:
        """Streams mock response events and computes simulated telemetry."""
        start_time = time.perf_counter()
        tokens_count = 0
        first_token_time: Optional[float] = None

        for item in simulate_mock_stream(prompt, max_tokens):
            now = time.perf_counter()
            if first_token_time is None:
                first_token_time = now
            tokens_count += 1

            self._send_sse_event(item)

            if tokens_count % 5 == 0:
                elapsed = now - start_time
                ttft_ms = (first_token_time - start_time) * 1000.0 if first_token_time else 0.0
                gen_time = max(0.001, now - first_token_time) if first_token_time else 0.001
                tps = tokens_count / gen_time
                self._send_sse_event({
                    "type": "stats",
                    "ttft_ms": round(ttft_ms, 1),
                    "tokens": tokens_count,
                    "tps": round(tps, 1),
                    "elapsed_s": round(elapsed, 2),
                })

        end_time = time.perf_counter()
        total_time_ms = (end_time - start_time) * 1000.0
        ttft_ms = ((first_token_time - start_time) * 1000.0) if first_token_time else 0.0
        decode_duration = max(0.001, end_time - (first_token_time or end_time))
        tpot_ms = (decode_duration / max(1, tokens_count - 1)) * 1000.0 if tokens_count > 1 else 0.0
        final_tps = tokens_count / decode_duration if decode_duration > 0 else 0.0

        self._send_sse_event({
            "type": "done",
            "ttft_ms": round(ttft_ms, 1),
            "tpot_ms": round(tpot_ms, 1),
            "tokens": tokens_count,
            "tps": round(final_tps, 1),
            "total_ms": round(total_time_ms, 1),
            "finish_reason": "stop",
        })

    def _stream_remote_response(
        self,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        retried: bool = False,
    ) -> None:
        """Proxies streaming or non-streaming response from remote endpoint and measures metrics."""
        request_url = url
        upgraded_to_stream_raw = False
        if (
            "aiplatform.googleapis.com" in url
            and url.endswith(":rawPredict")
            and payload.get("stream")
        ):
            with _STREAM_CAPABILITY_LOCK:
                can_try_stream = url not in _NO_STREAM_RAW_PREDICT_URLS
            if can_try_stream:
                request_url = url[: -len(":rawPredict")] + ":streamRawPredict"
                upgraded_to_stream_raw = True

        data_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(request_url, data=data_bytes, headers=headers, method="POST")

        start_time = time.perf_counter()
        first_token_time: Optional[float] = None
        tokens_count = 0
        saw_sse_data = False
        non_sse_lines: List[str] = []
        finish_reason: Optional[str] = None
        usage_completion_tokens: Optional[int] = None

        def record_piece(event_type: str, text_piece: str) -> None:
            nonlocal first_token_time, tokens_count
            now = time.perf_counter()
            if first_token_time is None:
                first_token_time = now
            tokens_count += 1
            self._send_sse_event({"type": event_type, "content": text_piece})

            if tokens_count % 5 == 0:
                elapsed = now - start_time
                ttft_ms = (first_token_time - start_time) * 1000.0
                decode_s = now - first_token_time
                rate_window = decode_s if decode_s >= 0.05 else max(0.001, elapsed)
                tps = tokens_count / max(0.001, rate_window)
                self._send_sse_event({
                    "type": "stats",
                    "ttft_ms": round(ttft_ms, 1),
                    "tokens": tokens_count,
                    "tps": round(tps, 1),
                    "elapsed_s": round(elapsed, 2),
                })

        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                for line in response:
                    decoded = line.decode("utf-8", errors="replace").strip()
                    if not decoded:
                        continue
                    if decoded == "data: [DONE]":
                        saw_sse_data = True
                        continue
                    if not decoded.startswith("data: "):
                        non_sse_lines.append(decoded)
                        continue

                    saw_sse_data = True
                    chunk_str = decoded[6:]
                    try:
                        chunk = json.loads(chunk_str)
                        usage = chunk.get("usage")
                        if isinstance(usage, dict) and usage.get("completion_tokens"):
                            usage_completion_tokens = int(usage["completion_tokens"])

                        choices = chunk.get("choices") or []
                        if choices:
                            choice0 = choices[0]
                            if choice0.get("finish_reason"):
                                finish_reason = choice0["finish_reason"]
                            delta = (
                                choice0.get("delta")
                                if isinstance(choice0.get("delta"), dict)
                                else choice0.get("message")
                                if isinstance(choice0.get("message"), dict)
                                else {}
                            )
                            reasoning_piece = (
                                delta.get("reasoning_content")
                                or delta.get("reasoning")
                                or ""
                            )
                            content_piece = (
                                delta.get("content")
                                or choice0.get("text")
                                or ""
                            )
                            if reasoning_piece:
                                record_piece("reasoning", reasoning_piece)
                            if content_piece:
                                record_piece("token", content_piece)
                    except json.JSONDecodeError:
                        continue

            # Fallback when upstream endpoint returns a single non-streaming JSON body
            if not saw_sse_data and non_sse_lines:
                try:
                    body_json = json.loads("\n".join(non_sse_lines))
                    usage = body_json.get("usage")
                    if isinstance(usage, dict) and usage.get("completion_tokens"):
                        usage_completion_tokens = int(usage["completion_tokens"])

                    choices = body_json.get("choices") or []
                    if choices:
                        choice0 = choices[0]
                        finish_reason = choice0.get("finish_reason") or finish_reason
                        msg = choice0.get("message") if isinstance(choice0.get("message"), dict) else {}
                        reasoning_full = msg.get("reasoning_content") or msg.get("reasoning") or ""
                        content_full = msg.get("content") or choice0.get("text") or ""
                        if reasoning_full:
                            record_piece("reasoning", reasoning_full)
                        if content_full:
                            record_piece("token", content_full)
                    elif isinstance(body_json.get("predictions"), list) and body_json["predictions"]:
                        pred0 = body_json["predictions"][0]
                        if isinstance(pred0, str) and pred0:
                            record_piece("token", pred0)
                        elif isinstance(pred0, dict):
                            pred_text = (
                                pred0.get("content")
                                or pred0.get("output")
                                or pred0.get("generated_text")
                                or ""
                            )
                            if pred_text:
                                record_piece("token", str(pred_text))
                except json.JSONDecodeError:
                    pass

            end_time = time.perf_counter()
            total_time_ms = (end_time - start_time) * 1000.0
            ttft_ms = ((first_token_time - start_time) * 1000.0) if first_token_time else total_time_ms
            raw_decode_s = max(0.0, end_time - (first_token_time or end_time))
            total_s = max(0.001, end_time - start_time)
            final_tokens = (
                usage_completion_tokens
                if (usage_completion_tokens and not saw_sse_data)
                else tokens_count
            )

            # Vertex :rawPredict buffers the entire SSE stream at the gateway and flushes all
            # chunks in a few milliseconds; fall back to turnaround duration to avoid bogus >10k tok/s.
            is_buffered_burst = (not saw_sse_data) or (
                final_tokens > 5 and raw_decode_s < 0.05 and (ttft_ms / 1000.0) > (raw_decode_s * 5.0)
            )
            if is_buffered_burst:
                final_tps = final_tokens / total_s if final_tokens > 0 else 0.0
                tpot_ms = (total_time_ms / final_tokens) if final_tokens > 0 else 0.0
            else:
                decode_duration = max(0.001, raw_decode_s)
                tpot_ms = (decode_duration / max(1, final_tokens - 1)) * 1000.0 if final_tokens > 1 else 0.0
                final_tps = final_tokens / decode_duration if final_tokens > 0 else 0.0

            self._send_sse_event({
                "type": "done",
                "ttft_ms": round(ttft_ms, 1),
                "tpot_ms": round(tpot_ms, 1),
                "tokens": final_tokens,
                "tps": round(final_tps, 1),
                "total_ms": round(total_time_ms, 1),
                "finish_reason": finish_reason,
            })

        except urllib.error.HTTPError as e:
            # Transparently fall back to :rawPredict when :streamRawPredict is unsupported on an endpoint
            if upgraded_to_stream_raw and e.code in (400, 404, 405, 501):
                try:
                    e.read()
                except Exception:
                    pass
                with _STREAM_CAPABILITY_LOCK:
                    _NO_STREAM_RAW_PREDICT_URLS.add(url)
                return self._stream_remote_response(url, headers, payload, retried=retried)

            if e.code == 401 and not retried and "aiplatform.googleapis.com" in url:
                fresh_token = TOKEN_MANAGER.get_token(force_refresh=True)
                if fresh_token:
                    headers["Authorization"] = f"Bearer {fresh_token}"
                    return self._stream_remote_response(url, headers, payload, retried=True)

            error_msg = f"HTTP {e.code}: {e.reason}"
            try:
                err_body = e.read().decode("utf-8")
                err_json = json.loads(err_body)
                if "error" in err_json and "message" in err_json["error"]:
                    error_msg = err_json["error"]["message"]
            except Exception:
                pass
            self._send_sse_event({"type": "error", "message": error_msg})

        except Exception as e:
            self._send_sse_event({"type": "error", "message": str(e)})


class LocalThreadingHTTPServer(ThreadingHTTPServer):
    """Avoids slow reverse-DNS socket.getfqdn() stalls on macOS loopback."""

    allow_reuse_address = True

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)


def find_free_port(start_port: int = 8080) -> int:
    """Finds an available local TCP port starting from start_port."""
    for p in range(start_port, start_port + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return start_port


def main() -> None:
    parser = argparse.ArgumentParser(
        description="fulcrum chat: Interactive Web Chat & Real-Time Telemetry Interface for deployed open-weight models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Launch chat web interface with the active deployment in local database
  python3 fulcrum/scripts/chat_web.py

  # Launch chat targeting a specific deployment ID
  python3 fulcrum/scripts/chat_web.py --id fulcrum-qwen3-8-27b

  # Launch chat targeting a direct Vertex AI Endpoint
  python3 fulcrum/scripts/chat_web.py --endpoint https://us-central1-aiplatform.googleapis.com/.../endpoints/123:rawPredict --model Qwen/Qwen3.8-27B

  # Run offline synthetic verification in mock mode
  python3 fulcrum/scripts/chat_web.py --mock --no-browser
""",
    )
    parser.add_argument("--id", "-i", type=str, help="Deployment ID from local deployments.json registry")
    parser.add_argument("--endpoint", "-e", type=str, help="Target API endpoint URL or host:port")
    parser.add_argument("--model", "-m", type=str, help="Model name identifier (e.g. google/gemma-3-12b-it)")
    parser.add_argument("--port", "-p", type=int, default=8080, help="Port to bind the chat web server (default: 8080)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1)")
    parser.add_argument("--mock", action="store_true", help="Simulate synthetic token streaming for offline testing")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically launch the web browser")

    args = parser.parse_args()

    # Resolve target deployment information
    try:
        target_url, resolved_model, dep_id, _ = resolve_deployment_target(
            identifier=args.id,
            endpoint=args.endpoint,
            model=args.model,
        )
    except Exception as e:
        if args.mock:
            target_url = "http://mock-service/v1/chat/completions"
            resolved_model = args.model or "mock-model"
            dep_id = None
        else:
            print(f"Error resolving deployment: {e}", file=sys.stderr)
            sys.exit(1)

    port = find_free_port(args.port)
    server_address = (args.host, port)

    # Attach context to request handler
    ChatRequestHandler.server_context = {
        "deployment_id": dep_id,
        "endpoint": target_url,
        "model": resolved_model,
        "mock": args.mock,
    }

    httpd = LocalThreadingHTTPServer(server_address, ChatRequestHandler)
    local_url = f"http://{args.host}:{port}"

    print("=" * 72)
    print("  /fulcrum chat: Web Chat & Live Inference Telemetry Interface")
    print("=" * 72)
    print(f"Target Model:       {resolved_model}")
    print(f"Target Endpoint:    {target_url}")
    print(f"Web Interface:      {local_url}")
    if args.mock:
        print("Mode:               MOCK SIMULATION (offline testing)")
    else:
        print("Auth Management:    Automatic Google Cloud IAM OAuth2 Token Active")
    print("=" * 72)
    print("Press Ctrl+C to terminate the web chat server.\n")

    if not args.no_browser and not args.mock:
        try:
            import webbrowser
            webbrowser.open(local_url)
        except Exception:
            pass

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down /fulcrum chat server.")
        httpd.server_close()


if __name__ == "__main__":
    main()
