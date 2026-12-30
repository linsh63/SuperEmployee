"""Self-contained browser Device Authorization verification page for Knowledger."""

from __future__ import annotations


VERIFY_PAGE_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Knowledger 设备授权确认</title>
  <style>
    :root {
      --bg: #f6f5f2;
      --surface: #ffffff;
      --border: #e3e0d8;
      --text: #1c1b18;
      --muted: #66635b;
      --accent: #1f4e5f;
      --accent-hover: #163946;
      --danger: #a63228;
      --danger-bg: #fdf2f1;
      --warn: #8a5600;
      --warn-bg: #fef7e6;
      --ok: #1d643b;
      --ok-bg: #edf7f1;
      --radius: 10px;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      font-size: 14px;
      line-height: 1.55;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px 16px;
    }
    .card {
      width: 100%;
      max-width: 480px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 28px;
      box-shadow: 0 2px 10px rgba(28, 27, 24, 0.05);
    }
    .brand {
      font-size: 12px;
      font-weight: 600;
      color: var(--accent);
      letter-spacing: 0.04em;
      margin-bottom: 6px;
    }
    h1 {
      font-size: 20px;
      font-weight: 600;
      margin: 0 0 6px 0;
    }
    .sub {
      color: var(--muted);
      margin: 0 0 20px 0;
      font-size: 13px;
    }
    .section {
      border-top: 1px solid var(--border);
      padding-top: 16px;
      margin-top: 16px;
    }
    .label {
      display: block;
      font-size: 12px;
      font-weight: 600;
      color: var(--muted);
      margin-bottom: 6px;
    }
    .code-row {
      display: flex;
      gap: 8px;
    }
    input[type="text"], input[type="email"], input[type="password"] {
      width: 100%;
      padding: 9px 12px;
      border: 1px solid var(--border);
      border-radius: 7px;
      font-size: 14px;
      color: var(--text);
      background: #fff;
    }
    input.code-input {
      font-family: var(--mono);
      font-weight: 600;
      letter-spacing: 0.06em;
      text-transform: uppercase;
    }
    input:focus {
      outline: 2px solid rgba(31, 78, 95, 0.2);
      border-color: var(--accent);
    }
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 9px 16px;
      border-radius: 7px;
      border: 1px solid transparent;
      font-size: 14px;
      font-weight: 500;
      cursor: pointer;
      white-space: nowrap;
    }
    .btn-primary {
      background: var(--accent);
      color: #fff;
    }
    .btn-primary:hover { background: var(--accent-hover); }
    .btn-primary:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-secondary {
      background: #fff;
      color: var(--text);
      border-color: var(--border);
    }
    .btn-secondary:hover { background: #f3f1ec; }
    .btn-danger {
      background: #fff;
      color: var(--danger);
      border-color: #e9c2be;
    }
    .btn-danger:hover { background: var(--danger-bg); }
    .actions {
      display: flex;
      gap: 10px;
      margin-top: 18px;
    }
    .actions .btn { flex: 1; }
    .meta-box {
      background: #faf9f6;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 14px;
      margin-top: 12px;
    }
    .meta-line {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      font-size: 13px;
      margin-bottom: 6px;
    }
    .meta-line:last-child { margin-bottom: 0; }
    .meta-key { color: var(--muted); }
    .scopes {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 8px;
    }
    .chip {
      font-family: var(--mono);
      font-size: 12px;
      padding: 3px 8px;
      border-radius: 6px;
      background: #eceae4;
      color: var(--text);
    }
    .chip-write {
      background: var(--warn-bg);
      color: var(--warn);
      border: 1px solid #f0d599;
    }
    .notice {
      padding: 10px 12px;
      border-radius: 7px;
      font-size: 13px;
      margin-top: 12px;
    }
    .notice-err { background: var(--danger-bg); color: var(--danger); border: 1px solid #f2c9c5; }
    .notice-ok { background: var(--ok-bg); color: var(--ok); border: 1px solid #b9e2c9; }
    .notice-warn { background: var(--warn-bg); color: var(--warn); border: 1px solid #f0d599; }
    .field { margin-bottom: 10px; }
    .proj-list {
      max-height: 180px;
      overflow-y: auto;
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 8px 10px;
      background: #fff;
    }
    .proj-item {
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 4px 0;
      font-size: 13px;
    }
    .proj-role {
      margin-left: auto;
      font-size: 11px;
      color: var(--muted);
      font-family: var(--mono);
    }
    .user-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 13px;
      padding: 8px 12px;
      border-radius: 7px;
      background: #faf9f6;
      border: 1px solid var(--border);
      margin-bottom: 12px;
    }
    .link-btn {
      background: none;
      border: none;
      color: var(--accent);
      cursor: pointer;
      font-size: 12px;
      padding: 0;
      text-decoration: underline;
    }
    .hidden { display: none; }
  </style>
</head>
<body>
  <main class="card">
    <div class="brand">KNOWLEDGER</div>
    <h1>设备授权确认</h1>
    <p class="sub">外部 CLI 或 Agent 正在请求以你的实时项目权限访问云端知识库（本机不会下载公共数据库）。</p>

    <div>
      <label class="label" for="codeInput">设备授权码（User Code）</label>
      <div class="code-row">
        <input id="codeInput" class="code-input" type="text" placeholder="KNW-XXXX" autocomplete="off" />
        <button id="lookupBtn" class="btn btn-secondary" type="button">查询</button>
      </div>
      <div id="deviceBox" class="meta-box hidden">
        <div class="meta-line"><span class="meta-key">客户端标签</span><strong id="devLabel">-</strong></div>
        <div class="meta-line"><span class="meta-key">状态</span><span id="devStatus">-</span></div>
        <div class="meta-line"><span class="meta-key">申请权限</span></div>
        <div id="devScopes" class="scopes"></div>
        <div id="writeWarn" class="notice notice-warn hidden">
          包含草案写入权限（proposal:write）：仅限项目 Owner 为过时文档生成暂存态修订草案，绝不直接覆盖正式文档。
        </div>
      </div>
    </div>

    <div id="authSection" class="section hidden">
      <div id="loginBox">
        <label class="label">登录 Knowledger 账号以确认授权</label>
        <div class="field"><input id="emailInput" type="email" placeholder="工作邮箱" autocomplete="username" /></div>
        <div class="field"><input id="passwordInput" type="password" placeholder="密码" autocomplete="current-password" /></div>
        <button id="loginBtn" class="btn btn-primary" type="button" style="width:100%">登录并加载可授权项目</button>
      </div>

      <div id="approveBox" class="hidden">
        <div class="user-bar">
          <span>当前身份：<strong id="userEmail">-</strong></span>
          <button id="switchUserBtn" class="link-btn" type="button">切换账号</button>
        </div>

        <label class="label">授权项目范围（始终与实时权限取交集）</label>
        <div class="proj-item" style="margin-bottom:6px">
          <input id="allProjectsChk" type="checkbox" checked />
          <label for="allProjectsChk"><strong>授权我当前有权的全部项目</strong></label>
        </div>
        <div id="projectList" class="proj-list hidden"></div>

        <div class="actions">
          <button id="denyBtn" class="btn btn-danger" type="button">拒绝</button>
          <button id="approveBtn" class="btn btn-primary" type="button">批准授权</button>
        </div>
      </div>
    </div>

    <div id="statusMsg" class="notice hidden"></div>
  </main>

  <script>
    (function () {
      const SCOPE_LABELS = {
        "qa:read": "qa:read（可信问答）",
        "brief:read": "brief:read（事实简报）",
        "space:read": "space:read（Space 文档读取）",
        "governance:read": "governance:read（过时文档巡检）",
        "proposal:write": "proposal:write（修订草案生成）"
      };

      const el = (id) => document.getElementById(id);
      let sessionToken = sessionStorage.getItem("team-pulse.token") || localStorage.getItem("team-pulse.token") || "";
      let currentCode = "";
      let currentInfo = null;
      let userProjects = [];

      function showNotice(kind, text) {
        const box = el("statusMsg");
        box.className = "notice " + (kind === "ok" ? "notice-ok" : kind === "warn" ? "notice-warn" : "notice-err");
        box.textContent = text;
        box.classList.remove("hidden");
      }

      function clearNotice() {
        el("statusMsg").classList.add("hidden");
      }

      async function lookupDevice(code) {
        clearNotice();
        const clean = (code || "").trim().toUpperCase();
        el("codeInput").value = clean;
        currentCode = clean;
        if (!clean) {
          el("deviceBox").classList.add("hidden");
          el("authSection").classList.add("hidden");
          return;
        }
        try {
          const resp = await fetch("/api/v1/knowledger/auth/device/info?user_code=" + encodeURIComponent(clean));
          const body = await resp.json();
          if (!resp.ok || !body.ok) {
            el("deviceBox").classList.add("hidden");
            el("authSection").classList.add("hidden");
            showNotice("err", (body.error && body.error.message) || "未找到该设备授权码，请检查是否已过期。");
            return;
          }
          currentInfo = body.data;
          el("devLabel").textContent = currentInfo.label || "knowledger-cli";
          el("devStatus").textContent = currentInfo.status + (currentInfo.status === "pending" && currentInfo.expires_in ? "（约 " + Math.ceil(currentInfo.expires_in / 60) + " 分钟内有效）" : "");
          const scopesWrap = el("devScopes");
          scopesWrap.replaceChildren();
          let hasWrite = false;
          for (const sc of (currentInfo.scopes || [])) {
            const chip = document.createElement("span");
            const isWrite = sc.endsWith(":write");
            if (isWrite) hasWrite = true;
            chip.className = isWrite ? "chip chip-write" : "chip";
            chip.textContent = SCOPE_LABELS[sc] || sc;
            scopesWrap.appendChild(chip);
          }
          el("writeWarn").classList.toggle("hidden", !hasWrite);
          el("deviceBox").classList.remove("hidden");

          if (currentInfo.status !== "pending") {
            el("authSection").classList.add("hidden");
            showNotice(currentInfo.status === "approved" || currentInfo.status === "consumed" ? "ok" : "warn",
              "该授权码当前状态为：" + currentInfo.status + "，无需重复操作。");
            return;
          }
          el("authSection").classList.remove("hidden");
          await refreshSession();
        } catch (err) {
          showNotice("err", "查询授权码失败：" + err.message);
        }
      }

      async function refreshSession() {
        if (!sessionToken) {
          el("loginBox").classList.remove("hidden");
          el("approveBox").classList.add("hidden");
          return;
        }
        try {
          const meResp = await fetch("/api/v1/auth/me", { headers: { Authorization: "Bearer " + sessionToken } });
          if (!meResp.ok) {
            sessionToken = "";
            el("loginBox").classList.remove("hidden");
            el("approveBox").classList.add("hidden");
            return;
          }
          const me = await meResp.json();
          el("userEmail").textContent = me.email || me.id;
          el("loginBox").classList.add("hidden");
          el("approveBox").classList.remove("hidden");

          const pResp = await fetch("/api/v1/projects", { headers: { Authorization: "Bearer " + sessionToken } });
          userProjects = pResp.ok ? await pResp.json() : [];
          renderProjects();
        } catch (err) {
          showNotice("err", "加载登录状态失败：" + err.message);
        }
      }

      function renderProjects() {
        const list = el("projectList");
        list.replaceChildren();
        for (const p of userProjects) {
          const row = document.createElement("label");
          row.className = "proj-item";
          const cb = document.createElement("input");
          cb.type = "checkbox";
          cb.value = p.id;
          cb.checked = true;
          const name = document.createElement("span");
          name.textContent = p.name || p.id;
          const role = document.createElement("span");
          role.className = "proj-role";
          role.textContent = p.role || "member";
          row.append(cb, name, role);
          list.appendChild(row);
        }
      }

      el("allProjectsChk").addEventListener("change", () => {
        el("projectList").classList.toggle("hidden", el("allProjectsChk").checked);
      });

      el("lookupBtn").addEventListener("click", () => lookupDevice(el("codeInput").value));

      el("loginBtn").addEventListener("click", async () => {
        clearNotice();
        const email = el("emailInput").value.trim();
        const password = el("passwordInput").value;
        if (!email || !password) {
          showNotice("err", "请输入邮箱和密码。");
          return;
        }
        el("loginBtn").disabled = true;
        try {
          const resp = await fetch("/api/v1/auth/login", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ email, password })
          });
          const body = await resp.json();
          if (!resp.ok || !body.access_token) {
            showNotice("err", "登录失败：" + (body.code || resp.status));
            return;
          }
          sessionToken = body.access_token;
          sessionStorage.setItem("team-pulse.token", sessionToken);
          el("passwordInput").value = "";
          await refreshSession();
        } catch (err) {
          showNotice("err", "登录请求异常：" + err.message);
        } finally {
          el("loginBtn").disabled = false;
        }
      });

      el("switchUserBtn").addEventListener("click", () => {
        sessionToken = "";
        sessionStorage.removeItem("team-pulse.token");
        el("loginBox").classList.remove("hidden");
        el("approveBox").classList.add("hidden");
      });

      async function submitDecision(approve) {
        clearNotice();
        let projectIds = null;
        if (approve && !el("allProjectsChk").checked) {
          projectIds = Array.from(el("projectList").querySelectorAll("input[type=checkbox]:checked")).map((c) => c.value);
          if (!projectIds.length) {
            showNotice("err", "请至少勾选一个授权项目，或选择授权全部项目。");
            return;
          }
        }
        el("approveBtn").disabled = true;
        el("denyBtn").disabled = true;
        try {
          const resp = await fetch("/api/v1/knowledger/auth/device/approve", {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              Authorization: "Bearer " + sessionToken
            },
            body: JSON.stringify({
              user_code: currentCode,
              project_ids: projectIds,
              approve
            })
          });
          const body = await resp.json();
          if (!resp.ok || !body.ok) {
            showNotice("err", (body.error && body.error.message) || "提交授权结果失败。");
            return;
          }
          el("authSection").classList.add("hidden");
          el("devStatus").textContent = approve ? "approved" : "denied";
          showNotice(approve ? "ok" : "warn", approve
            ? "授权已批准！请返回终端执行第二步 --device-code 命令领取作用域令牌。"
            : "已拒绝此次设备授权请求。");
        } catch (err) {
          showNotice("err", "提交失败：" + err.message);
        } finally {
          el("approveBtn").disabled = false;
          el("denyBtn").disabled = false;
        }
      }

      el("approveBtn").addEventListener("click", () => submitDecision(true));
      el("denyBtn").addEventListener("click", () => submitDecision(false));

      const params = new URLSearchParams(window.location.search);
      const initialCode = params.get("code") || params.get("user_code") || "";
      if (initialCode) {
        lookupDevice(initialCode);
      }
    })();
  </script>
</body>
</html>
"""


def render_verify_page() -> str:
    return VERIFY_PAGE_HTML
