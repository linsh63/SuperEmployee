const $ = (query, root = document) => root.querySelector(query);
const state = {
  token: sessionStorage.getItem("team-pulse.token"),
  actor: null, projects: [], rooms: [], project: null, room: null, view: "group",
  historyPages: 1, before: null, conversation: null, imports: [],
};

const labels = {
  open: "待跟进", decided: "已拍板", cancelled: "已撤销", proposal: "提议",
  owner_decision: "Owner 拍板", reported_decision: "转述结论", suspected_rule_change: "疑似规则变更",
  schedule_change: "改期", cancellation: "撤销", answered: "已回答", clarify: "需要澄清",
  pending_confirmation: "待确认", insufficient_evidence: "证据不足", private_delivery: "站内定向投递",
  queued: "已入队", running: "处理中", classified: "已分诊", ready: "可读取", failed: "处理失败",
  Pending: "待发布", Published: "已发布", Deprecated: "已替代",
};

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}
const empty = (text) => el("p", text, "empty");
const badge = (value) => el("span", labels[value] || value, "tag");
const time = (value) => new Intl.DateTimeFormat("zh-CN", {
  month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
}).format(new Date(typeof value === "number" ? value * 1000 : value));
const idPath = (value) => encodeURIComponent(value);
const eventId = () => Array.from(crypto.getRandomValues(new Uint8Array(16)),
  (value) => value.toString(16).padStart(2, "0")).join("");

function describe(error) {
  const friendly = {
    not_found: "资源已不可见，或你没有访问权限。", invalid_credentials: "邮箱或密码不正确。",
    authentication_required: "请重新登录。", model_not_configured: "当前服务还未配置问答模型。",
    model_unavailable: "模型暂时不可用，请稍后重试。", project_management_required: "此操作需要项目 Owner。",
    group_audience_not_confirmed: "群成员名单待核验。", stale_base_version: "当前版本已更新，请重新选择基线。",
    governed_source_required: "请选择已纳入版本治理的资料。", rate_limited: "请求过多，请稍后重试。",
    invalid_request: "请检查填写内容和选择项。",
  };
  const code = error.payload?.code;
  return friendly[code] || code || error.message;
}

function notice(message = "") {
  $("#notice").textContent = message;
  $("#notice").hidden = !message;
}

function clearSession() {
  state.token = null;
  state.actor = null;
  state.projects = [];
  state.rooms = [];
  state.project = null;
  state.room = null;
  state.historyPages = 1;
  state.before = null;
  state.conversation = null;
  state.imports = [];
  sessionStorage.removeItem("team-pulse.token");
  for (const dialog of document.querySelectorAll("dialog[open]")) dialog.close();
  for (const id of ["rooms", "projects", "group-history", "inbox-items", "answers", "matters", "detail-body"]) {
    $("#" + id).replaceChildren();
  }
  for (const form of document.querySelectorAll("form")) form.reset();
  delete $("#group-compose").dataset.pending;
  delete $("#group-compose").dataset.eventId;
  notice();
  $("#app").hidden = true;
  $("#login-screen").hidden = false;
}

async function api(path, {method = "GET", body, raw = false} = {}) {
  if (!path.startsWith("/") || path.startsWith("//")) throw Error("无效的站内资源链接。");
  const token = state.token;
  const headers = {};
  if (token) headers.Authorization = "Bearer " + token;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const result = await fetch("/api/v1" + path, {
    method, headers, body: body === undefined ? undefined : JSON.stringify(body), redirect: "error", cache: "no-store",
  });
  if (state.token !== token) throw new DOMException("Session changed", "AbortError");
  if (!result.ok) {
    const payload = await result.json().catch(() => ({}));
    if (result.status === 401 && token) clearSession();
    throw Object.assign(Error("请求失败（" + result.status + "）"), {payload});
  }
  return result.status === 204 ? null : raw ? result.text() : result.json();
}

function button(title, action, className = "soft") {
  const node = el("button", title, className);
  node.type = "button";
  node.addEventListener("click", async () => {
    node.disabled = true;
    try { await action(); }
    catch (error) { if (error.name !== "AbortError") notice(describe(error)); }
    finally { node.disabled = false; }
  });
  return node;
}

function submit(form, action, errorBox) {
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const controls = [...form.querySelectorAll("button:not([type]),button[type=submit]")];
    controls.forEach((node) => { node.disabled = true; });
    if (errorBox) errorBox.textContent = "";
    try { await action(new FormData(form), event.submitter); }
    catch (error) {
      if (error.name === "AbortError") return;
      if (errorBox) errorBox.textContent = describe(error);
      else notice(describe(error));
    } finally { controls.forEach((node) => { node.disabled = false; }); }
  });
}

function panel(title, content) {
  $("#detail-title").textContent = title;
  $("#detail-body").replaceChildren(content);
  if (!$("#detail-modal").open) $("#detail-modal").showModal();
}

async function showSource(sourceId, locator) {
  const path = "/sources/" + idPath(sourceId);
  const info = await api(path);
  const source = await api(path + "/raw", {raw: true});
  const wrap = el("div");
  wrap.append(el("p", locator || projectName(info.project_id)), el("pre", source));
  if (info.origin?.container_name) {
    wrap.append(button("打开原始纪要或消息", async () => {
      const original = await api("/containers/" + idPath(info.origin.container_id) + "/raw", {raw: true});
      panel(info.origin.container_name, el("pre", original));
    }, "text-button"));
  }
  panel(info.origin?.container_name || info.name, wrap);
}

function answerCard(result) {
  const card = el("article", null, "card message bot");
  const header = el("div", null, "card-title");
  header.append(el("h3", "Team Pulse Bot"), badge(result.status));
  card.append(header, el("p", result.answer));
  for (const cite of result.citations || []) {
    const title = projectName(cite.project_id) + " · " + (cite.locator || "查看引用");
    card.append(button(title, () => showSource(cite.source_id, cite.locator), "text-button"));
  }
  return card;
}

const projectName = (id) => state.projects.find((project) => project.id === id)?.name || "来源";
const roomName = (room) => room.name.replace(/\.[^.]+$/, "");

function messageCard(message) {
  const card = el("article", null, "card message" + (message.author === state.actor.email ? " self" : ""));
  card.append(el("p", message.author + " · " + time(message.created_at), "meta"), el("p", message.text));
  return card;
}

async function refreshGroup({scroll = false} = {}) {
  const id = state.room;
  const root = $("#group-history");
  if (!id) {
    root.replaceChildren(empty("当前账号没有可访问的协同群。"));
    return;
  }
  try {
    const path = "/containers/" + idPath(id) + "/messages";
    const data = await api(path);
    const rows = [...data.messages];
    let before = data.next_before;
    for (let page = 1; page < state.historyPages && before && id === state.room; page++) {
      const previous = await api(path + "?before=" + before);
      before = previous.next_before;
      rows.unshift(...previous.messages);
    }
    if (id !== state.room) return;
    state.before = before;
    const feed = [
      ...rows.map((row) => ({time: row.created_at, node: messageCard(row)})),
      ...data.bot_replies.map((reply) => ({time: reply.created_at, node: answerCard(reply)})),
    ].sort((left, right) => left.time - right.time).map((item) => item.node);
    const existing = [...root.querySelectorAll("[data-local-reply]")];
    const previous = root.scrollTop;
    root.replaceChildren(...(state.before ? [button("载入更早消息", loadOlder)] : []),
      ...(feed.length ? feed : [empty("这个群还没有消息。")]), ...existing);
    root.scrollTop = scroll ? root.scrollHeight : previous;
  } catch (error) {
    if (error.payload?.code !== "not_found") throw error;
    if (id === state.room) {
      state.historyPages = 1;
      state.before = null;
      root.replaceChildren(empty("此群当前不可访问。"));
      $("#group-compose").hidden = true;
    }
  }
}

async function loadOlder() {
  if (!state.before) return;
  state.historyPages += 1;
  await refreshGroup();
}

async function refreshInbox() {
  const [messages, tasks] = await Promise.all([api("/inbox"), api("/tasks")]);
  const feed = [
    ...messages.map((message) => ({...message, type: "message"})),
    ...tasks.map((task) => ({...task, type: "task"})),
  ].sort((a, b) => new Date(b.created_at || b.delivered_at) - new Date(a.created_at || a.delivered_at));
  const root = $("#inbox-items");
  if (!feed.length) return root.replaceChildren(empty("收件箱暂无消息。"));
  root.replaceChildren(...feed.map((entry) => {
    const card = el("article", null, "card");
    const isTask = entry.type === "task";
    card.append(el("h3", entry.kind === "answer" ? "Bot 的定向回答" : entry.title));
    if (isTask) {
      card.append(el("p", entry.group_name + " · " + (entry.status === "pending" ? "待确认" : "已确认"), "meta"));
      card.append(button("查看规则版本", () => showVersion(entry.version_id), "text-button"));
      if (entry.status === "pending") card.append(button("确认已处理", async () => {
        await api("/tasks/" + idPath(entry.id) + "/confirm", {method: "POST", body: {confirmed: true}});
        await refreshInbox();
      }, "primary"));
    } else {
      if (entry.kind === "matter_review") {
        card.append(el("p", entry.project_name + " · " + labels[entry.matter_state], "meta"));
      }
      card.append(button("打开消息", async () => {
        const message = await api("/inbox/" + idPath(entry.id));
        const resourceId = message.resource_path.split("/").at(-1);
        if (message.kind === "change_review") {
          await showVersion(resourceId);
        } else if (message.kind === "matter_review") {
          await showMatter(resourceId, {fromReview: true});
        } else {
          const run = await api("/runs/" + idPath(resourceId));
          panel("Bot 的定向回答", answerCard(run));
        }
        await api("/inbox/" + idPath(entry.id) + "/read", {method: "POST"});
      }, "text-button"));
    }
    return card;
  }));
}

async function selectView(view) {
  state.view = view;
  for (const name of ["group", "ask", "inbox"]) {
    $("#" + name + "-view").hidden = name !== view;
    $('[data-view="' + name + '"]').setAttribute("aria-pressed", String(name === view));
  }
  const title = {group: "协同群聊", ask: "个人问答", inbox: "收件箱"};
  $("#view-title").textContent = title[view];
  const room = state.rooms.find((candidate) => candidate.id === state.room);
  $("#view-subtitle").textContent = view === "group" && room ? roomName(room) : "";
  $("#group-compose").hidden = !state.room;
  if (view === "group") return refreshGroup();
  if (view === "inbox") return refreshInbox();
}

function navigation() {
  $("#rooms").replaceChildren(...state.rooms.map((room) => {
    const node = button(roomName(room), async () => {
      state.room = room.id;
      state.historyPages = 1;
      state.before = null;
      $("#group-history").replaceChildren();
      navigation();
      await selectView("group");
    });
    node.setAttribute("aria-pressed", String(room.id === state.room));
    return node;
  }));
  $("#projects").replaceChildren(...state.projects.map((project) => {
    const node = button(project.name, async () => {
      state.project = project.id;
      navigation();
      await refreshActivity();
    });
    node.setAttribute("aria-pressed", String(project.id === state.project));
    return node;
  }));
}

async function refreshActivity() {
  const project = state.project;
  const root = $("#matters");
  $("#project-label").textContent = project ? projectName(project) : "";
  if (!project) return root.replaceChildren(empty("当前账号没有项目。"));
  const matters = await api("/projects/" + idPath(project) + "/matters");
  if (project !== state.project) return;
  const cards = matters.map((matter) => {
    const card = el("article", null, "card");
    const title = el("div", null, "card-title");
    title.append(el("h3", "事项"), badge(matter.state));
    card.append(title, el("p", "更新于 " + time(matter.updated_at), "meta"),
      button("查看时间线", () => showMatter(matter.id), "text-button"));
    return card;
  });
  const uploads = state.imports.map((item) => {
    const card = el("article", null, "card");
    card.append(el("h3", item.name), button("查看分诊进度", () => showImport(item.id), "text-button"));
    return card;
  });
  root.replaceChildren(...cards, ...uploads);
  if (!cards.length) root.prepend(empty("当前项目暂无跟进事项。"));
}

async function showImport(id) {
  const result = await api("/containers/" + idPath(id));
  const card = el("div", null, "card");
  card.append(badge(result.status), el("p", "事实索引 · " + (labels[result.index_status] || result.index_status)));
  for (const segment of result.segments) {
    const row = el("div", null, "card-title");
    row.append(el("p", [labels[segment.evidence_kind || segment.kind] || segment.kind,
      ...segment.project_ids.map(projectName)].join(" · ")));
    const source = segment.source_id || segment.change_source_id;
    if (source) row.append(button("证据", () => showSource(source), "text-button"));
    card.append(row);
  }
  card.append(button("更新状态", () => showImport(id)));
  panel(result.name, card);
}

async function showMatter(id, {fromReview = false} = {}) {
  const matter = await api("/matters/" + idPath(id));
  const list = el("ol", null, "timeline");
  for (const entry of matter.entries) {
    const item = el("li", null, "card");
    item.append(badge(entry.kind), el("p", time(entry.occurred_at) + " · " +
      (entry.origin.container_name || "授权片段"), "meta"));
    item.append(button("查看原话", () => showSource(entry.source_id, entry.origin.record_id), "text-button"));
    list.append(item);
  }
  const content = el("div", null, "activity-body");
  content.append(badge(matter.state));
  if (fromReview && matter.state === "open") {
    content.append(el("p", "核对下方原话后，可在协同群补充项目与结论，Bot 会继续跟进。"));
  }
  content.append(list);
  for (const release of matter.publications) {
    content.append(button("查看发布与回归", () => showVersion(release), "text-button"));
  }
  const owns = state.projects.some((p) => p.id === matter.project_id && p.role === "owner");
  if (owns && matter.state === "decided") {
    content.append(button("发布规则并通知成员", () => publishPanel(matter), "primary"));
  }
  content.append(button("刷新时间线", () => showMatter(id, {fromReview})));
  panel(projectName(matter.project_id) + " · 事项时间线", content);
}

async function showVersion(id) {
  const path = "/changes/" + idPath(id);
  const change = await api(path);
  const content = el("div", null, "activity-body");
  content.append(badge(change.status), el("p", change.summary || change.rule_key));
  if (change.effective_at) content.append(el("p", "生效时间 " + time(change.effective_at)));
  content.append(button("查看规则原文", () => showSource(change.source_id), "text-button"));
  if (state.projects.some((p) => p.id === change.project_id && p.role === "owner")) {
    try {
      const regression = await api(path + "/regressions");
      content.append(el("h3", "发布回归"), badge(regression.status));
      if (regression.result) {
        content.append(el("p", regression.result.passed ? "发布前后校验通过" : "回归有异常，待复核"));
        for (const [phase, title] of [["before", "发布前"], ["after", "发布后"]]) {
          const result = regression.result.phases?.[phase];
          if (!result) continue;
          const card = el("div", null, "card");
          const citationsOK = result.expected_source_cited !== false && !result.excluded_source_in_context;
          card.append(el("h4", title), el("p", citationsOK ? "证据检查通过" : "证据检查异常"));
          card.append(button("查看" + title + "回答", async () => {
            const run = await api("/runs/" + idPath(result.run_id));
            const detail = el("div", null, "activity-body");
            detail.append(answerCard(run), button("返回版本", () => showVersion(id)));
            panel(title + "回归回答", detail);
          }, "text-button"));
          content.append(card);
        }
      }
      content.append(button("刷新回归", () => showVersion(id)));
    } catch (error) {
      if (error.payload?.code !== "not_found") throw error;
    }
  }
  panel("规则版本", content);
}

function field(title, input) {
  const node = el("label", title);
  node.append(input);
  return node;
}

function input(name, placeholder = "") {
  const node = el("input");
  node.name = name;
  node.placeholder = placeholder;
  node.required = true;
  return node;
}

function checks(name, options) {
  return options.map(({id, label}) => {
    const node = el("input");
    node.name = name;
    node.type = "checkbox";
    node.value = id;
    const wrapper = el("label", null, "check");
    wrapper.append(node, document.createTextNode(label));
    return wrapper;
  });
}

function groupFields(members, canRemove) {
  const group = el("fieldset");
  group.append(el("legend", "通知分组"),
    field("分组名称", input("group-name", "例如：运营")),
    ...checks("recipients", members.map((m) => ({id: m.id, label: m.email}))));
  if (canRemove) group.append(button("移除此组", () => group.remove(), "text-button"));
  return group;
}

async function publishPanel(matter) {
  const project = idPath(matter.project_id);
  const [changes, members, sources] = await Promise.all([
    api("/projects/" + project + "/changes"), api("/projects/" + project + "/members"),
    api("/projects/" + project + "/sources"),
  ]);
  const content = el("div", null, "activity-body");
  const pending = changes.filter((item) => item.status === "Pending");
  content.append(draftForm(matter, changes, sources));
  if (!pending.length) {
    content.append(empty("准备好候选规则后，可在这里确认发布并派发。"));
    return panel("发布规则", content);
  }
  const form = el("form", null, "publish-form");
  const select = el("select");
  select.name = "version";
  select.required = true;
  for (const item of pending) {
    const option = el("option", item.summary || item.rule_key);
    option.value = item.id;
    select.append(option);
  }
  const groups = el("div", null, "publish-form");
  groups.append(groupFields(members, false));
  const approval = el("input");
  approval.type = "checkbox";
  approval.required = true;
  approval.name = "confirmed";
  const approvalLabel = el("label", null, "check");
  approvalLabel.append(approval, document.createTextNode("我确认此版本和通知范围"));
  const errorBox = el("p", "", "error");
  const publish = el("button", "确认发布并派发", "primary");
  form.append(field("候选版本", select), field("回归问题", input("question", "发布后要重问什么？")), groups,
    button("添加分组", () => groups.append(groupFields(members, true))), approvalLabel, errorBox, publish);
  submit(form, async (data) => {
    const dispatch = [...groups.querySelectorAll("fieldset")].map((group) => ({
      name: $('[name="group-name"]', group).value.trim(),
      assignee_ids: [...group.querySelectorAll('input[name="recipients"]:checked')].map((item) => item.value),
    }));
    if (dispatch.some((entry) => !entry.name || !entry.assignee_ids.length)) throw Error("请为每组填写名称并选择成员。");
    const id = data.get("version");
    await api("/changes/" + idPath(id) + "/publish", {method: "POST", body: {
      confirmed: true, followup: {matter_id: matter.id, regression_question: data.get("question").trim(), groups: dispatch},
    }});
    notice("规则已发布，回归和成员待办已入队。");
    await showVersion(id);
    await refreshActivity();
  }, errorBox);
  content.append(form);
  panel("发布规则", content);
}

function draftForm(matter, changes, sources) {
  const form = el("form", null, "publish-form card");
  const prepared = sources.filter((item) => item.governed && item.status === "ready");
  const source = el("select");
  source.name = "source";
  const first = el("option", "录入新规则正文");
  first.value = "";
  source.append(first);
  for (const item of prepared) {
    const option = el("option", item.name);
    option.value = item.id;
    source.append(option);
  }
  const body = el("textarea");
  body.name = "body";
  body.rows = 3;
  const key = input("key", "例如：review-window");
  key.pattern = "[a-z0-9][a-z0-9._\\-]*";
  const errorBox = el("p", "", "error");
  form.append(el("h3", "发起候选版本"), field("规则编号", key), field("候选资料", source),
    field("新规则正文", body), field("版本说明", input("summary")), errorBox, el("button", "保存候选版本", "soft"));
  submit(form, async (data) => {
    const ruleKey = data.get("key").trim();
    const base = changes.find((row) => row.rule_key === ruleKey && row.status === "Published");
    const project = idPath(matter.project_id);
    let candidate = data.get("source");
    if (!candidate) {
      if (!data.get("body").trim()) throw Error("请填写规则正文或选择候选资料。");
      const imported = await api("/projects/" + project + "/sources", {method: "POST", body: {
        filename: ruleKey + ".md", content: data.get("body"), governed: true,
      }});
      candidate = imported.id;
      notice("正在处理候选规则资料。");
      for (let attempt = 0; attempt < 24; attempt++) {
        const item = await api("/sources/" + idPath(candidate));
        if (item.status === "ready") break;
        if (item.status === "failed" || attempt === 23) throw Error("候选资料仍不可用，请核对 Worker 后重试。");
        await new Promise((resolve) => setTimeout(resolve, 750));
      }
    }
    await api("/changes", {method: "POST", body: {
      project_id: matter.project_id, source_id: candidate, rule_key: ruleKey,
      summary: data.get("summary").trim(), base_version_id: base?.id || null,
    }});
    notice("候选版本已保存，等待 Owner 确认。");
    await publishPanel(matter);
  }, errorBox);
  return form;
}

async function updateUploadReaders() {
  const form = $("#upload-form");
  const projects = new FormData(form).getAll("projects");
  const readers = new Set(new FormData(form).getAll("readers"));
  const ownerProjects = projects.filter((id) => id !== "shared" && state.projects.some(
    (project) => project.id === id && project.role === "owner"));
  const entries = await Promise.all(ownerProjects.map((id) => api("/projects/" + idPath(id) + "/members")));
  if (projects.join(",") !== new FormData(form).getAll("projects").join(",")) return;
  const options = [...new Map(entries.flat().map((m) => [m.id, {id: m.id, label: m.email}])).values()]
    .filter((member) => member.id !== state.actor?.id);
  const area = $("#upload-readers");
  area.replaceChildren(el("legend", "可读成员"), ...checks("readers", options));
  for (const item of area.querySelectorAll("input")) item.checked = readers.has(item.value);
  if (!options.length) area.append(el("p", "当前仅上传者可读。", "meta"));
}

async function openUpload() {
  const dialog = $("#upload-modal");
  $("#upload-error").textContent = "";
  const available = state.projects.filter((p) => p.id !== "shared" || p.role === "owner");
  $("#upload-projects").replaceChildren(el("legend", "涉及项目"),
    ...checks("projects", available.map((p) => ({id: p.id, label: p.name}))));
  for (const item of $("#upload-projects").querySelectorAll("input")) item.checked = item.value === state.project;
  await updateUploadReaders();
  if (!dialog.open) dialog.showModal();
}

async function loadAccount() {
  const [actor, projects, rooms] = await Promise.all([api("/auth/me"), api("/projects"), api("/rooms")]);
  state.actor = actor;
  state.projects = projects;
  state.rooms = rooms;
  state.project = projects.find((item) => item.id !== "shared")?.id || projects[0]?.id || null;
  state.room = rooms[0]?.id || null;
  $("#identity").textContent = actor.email;
  $("#login-screen").hidden = true;
  $("#app").hidden = false;
  navigation();
  await Promise.all([selectView(rooms.length ? "group" : "ask"), refreshActivity()]);
}

submit($("#login"), async (data) => {
  const login = await api("/auth/login", {method: "POST", body: {
    email: data.get("email"), password: data.get("password"),
  }});
  state.token = login.access_token;
  sessionStorage.setItem("team-pulse.token", state.token);
  await loadAccount();
}, $("#login-error"));

$("#logout").addEventListener("click", async () => {
  try { await api("/auth/logout", {method: "POST"}); }
  finally { clearSession(); }
});
for (const link of document.querySelectorAll("[data-view]")) {
  link.addEventListener("click", () => selectView(link.dataset.view).catch((error) => {
    if (error.name !== "AbortError") notice(describe(error));
  }));
}
for (const control of document.querySelectorAll("[data-close]")) {
  control.addEventListener("click", () => control.closest("dialog").close());
}
$("#open-upload").addEventListener("click", () => openUpload().catch((error) => notice(describe(error))));
$("#upload-projects").addEventListener("change", () => updateUploadReaders().catch((error) => {
  $("#upload-error").textContent = describe(error);
}));
$("#refresh").addEventListener("click", async () => {
  try {
    state.rooms = await api("/rooms");
    if (!state.rooms.some((room) => room.id === state.room)) {
      state.room = state.rooms[0]?.id || null;
      state.before = null;
      state.historyPages = 1;
      $("#group-history").replaceChildren();
    }
    navigation();
    await Promise.all([refreshActivity(), selectView(state.view)]);
  }
  catch (error) { if (error.name !== "AbortError") notice(describe(error)); }
});

submit($("#upload-form"), async (data) => {
  const file = data.get("file");
  if (file?.size > 500000) throw Error("资料超过 500 KB。");
  const content = file?.size ? await file.text() : data.get("content").trim();
  const projects = data.getAll("projects");
  if (!content || !projects.length) throw Error("请选择涉及项目，并提供文件或正文。");
  const kind = data.get("kind");
  const filename = file?.size ? file.name : kind === "meeting" ? "项目纪要.txt" : "综合文档.txt";
  const queued = await api("/containers", {method: "POST", body: {
    filename, content, kind, project_ids: projects, reader_ids: data.getAll("readers"),
  }});
  state.imports.unshift({id: queued.id, name: filename});
  $("#upload-form").reset();
  $("#upload-modal").close();
  notice("资料已入队，Bot 将在后台分诊。");
  await refreshActivity();
}, $("#upload-error"));

submit($("#group-compose"), async (data, sender) => {
  const room = state.room;
  const text = data.get("text").trim();
  if (!text || !room) return;
  const value = sender?.value || "message";
  if (value === "message") {
    // Keep the same event key for a retry of the same text after an uncertain HTTP result.
    const key = JSON.stringify([room, text]);
    const form = $("#group-compose");
    if (form.dataset.pending !== key) {
      form.dataset.pending = key;
      form.dataset.eventId = eventId();
    }
    await api("/containers/" + idPath(room) + "/messages", {
      method: "POST", body: {event_id: form.dataset.eventId, text},
    });
    delete form.dataset.pending;
    delete form.dataset.eventId;
    if (state.room === room) {
      $("#message-text").value = "";
      await refreshGroup({scroll: true});
    }
  } else {
    const result = await api("/qa/ask", {method: "POST", body: {question: text, container_id: room}});
    if (state.room === room) {
      $("#message-text").value = "";
      if (result.status === "private_delivery") {
        const card = answerCard(result);
        card.dataset.localReply = "true";
        $("#group-history").append(card);
      }
      await refreshGroup({scroll: true});
    }
  }
});

submit($("#ask-compose"), async (data) => {
  const question = data.get("question").trim();
  if (!question) return;
  const result = await api("/qa/ask", {method: "POST", body: {
    question, ...(state.conversation ? {conversation_id: state.conversation} : {}),
  }});
  state.conversation = result.conversation_id;
  const asked = el("article", null, "card message self");
  asked.append(el("p", question));
  $("#question-text").value = "";
  $("#answers").append(asked, answerCard(result));
  $("#answers").scrollTop = $("#answers").scrollHeight;
});

let refreshing = false;
setInterval(async () => {
  if (!state.actor || document.hidden || refreshing || document.querySelector("dialog[open]")) return;
  refreshing = true;
  try {
    await Promise.all([refreshActivity(), ...(state.view === "group" ? [refreshGroup()] :
      state.view === "inbox" ? [refreshInbox()] : [])]);
  } catch (error) {
    if (error.name !== "AbortError" && state.actor) notice(describe(error));
  } finally { refreshing = false; }
}, 8000);

let feishuPollTimer = null;

async function initAuthMode() {
  try {
    const cfg = await api("/auth/config");
    if (cfg.feishu_enabled || cfg.auth_mode === "feishu") {
      $("#feishu-login-box").hidden = false;
    }
    if (!cfg.password_login_enabled) {
      $("#login").hidden = true;
    }
  } catch {
    // Keep default form visible if config probe fails.
  }
}

$("#feishu-start")?.addEventListener("click", async () => {
  $("#login-error").textContent = "";
  if (feishuPollTimer) { clearTimeout(feishuPollTimer); feishuPollTimer = null; }
  try {
    const started = await api("/auth/feishu/device/start", {method: "POST", body: {label: "workbench"}});
    const data = started.data;
    $("#feishu-code").textContent = data.user_code;
    $("#feishu-link").href = data.verification_url;
    $("#feishu-pending").hidden = false;
    window.open(data.verification_url, "_blank", "noopener,noreferrer");
    const poll = async (delayMs) => {
      try {
        const res = await api("/auth/feishu/device/token", {
          method: "POST", body: {device_code: data.device_code},
        });
        if (res.data?.status === "approved" && res.data.access_token) {
          state.token = res.data.access_token;
          sessionStorage.setItem("team-pulse.token", state.token);
          $("#feishu-pending").hidden = true;
          await loadAccount();
          return;
        }
        feishuPollTimer = setTimeout(() => poll(res.data?.slow_down ? delayMs + 2000 : delayMs), delayMs);
      } catch (error) {
        $("#feishu-pending").hidden = true;
        $("#login-error").textContent = describe(error);
      }
    };
    feishuPollTimer = setTimeout(() => poll(Math.max(2000, (data.interval || 3) * 1000)), Math.max(2000, (data.interval || 3) * 1000));
  } catch (error) {
    $("#login-error").textContent = describe(error);
  }
});

initAuthMode();

if (state.token) loadAccount().catch((error) => {
  clearSession();
  $("#login-error").textContent = describe(error);
});
