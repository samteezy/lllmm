// Everything that changes something goes through /api/v1. The pages themselves are rendered by the
// server; live parts are fetched again and patched in place.
"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

// ---- API ----

async function api(method, path, body) {
  const options = { method, headers: { Accept: "application/json" } };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch("/api/v1" + path, options);
  } catch {
    throw new Error("The app could not be reached. Check that it is running and try again.");
  }
  if (response.status === 204) return null;
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    if (data?.error?.code === "login_required") {
      location.assign("/login?next=" + encodeURIComponent(location.pathname + location.search));
    }
    const error = new Error(data?.error?.message || `The request failed (${response.status}).`);
    error.code = data?.error?.code;
    throw error;
  }
  return data;
}

// ---- Messages and dialogs ----

let toastTimer;
function toast(message, isError = false) {
  const box = $("#toast");
  box.textContent = message;
  box.className = isError ? "show error-toast" : "show";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { box.className = ""; box.textContent = ""; }, isError ? 10000 : 4000);
}

function showError(root, message) {
  const line = root && $("[data-error]", root);
  if (!line) { if (message) toast(message, true); return; }
  line.textContent = message || "";
  line.hidden = !message;
}

// Runs one action: the button cannot be pressed twice, and a failure is shown next to it.
async function run(control, work, errorRoot) {
  if (control) control.disabled = true;
  showError(errorRoot, "");
  try {
    await work();
    return true;
  } catch (error) {
    showError(errorRoot, error.message);
    return false;
  } finally {
    if (control) control.disabled = false;
  }
}

function ask({ title, text, warning, option, checked = false, button, danger = false, work }) {
  const dialog = $("#confirm");
  $("h2", dialog).textContent = title;
  $("[data-text]", dialog).textContent = text;
  const warn = $("[data-warning]", dialog);
  warn.textContent = warning || "";
  warn.hidden = !warning;
  const label = $("[data-option]", dialog);
  label.hidden = !option;
  $("input", label).checked = checked;
  $("span", label).textContent = option || "";
  showError(dialog, "");
  const confirm = $("[data-confirm]", dialog);
  confirm.textContent = button;
  confirm.className = danger ? "primary danger" : "primary";
  confirm.onclick = async () => {
    if (await run(confirm, () => work($("input", label).checked), dialog)) dialog.close();
  };
  dialog.showModal();
}

// ---- Times ----

const relative = new Intl.RelativeTimeFormat("en", { numeric: "auto" });

// Calendar days, so that "tomorrow" is never the day after it.
function daysAway(date) {
  const midnight = (moment) => new Date(moment.getFullYear(), moment.getMonth(), moment.getDate());
  return Math.round((midnight(date) - midnight(new Date())) / 86400000);
}

function localise(root) {
  for (const element of $$("time[data-relative]", root)) {
    const date = new Date(element.getAttribute("datetime"));
    if (Number.isNaN(date.getTime())) continue;
    const seconds = (date - Date.now()) / 1000;
    const away = Math.abs(seconds);
    let text;
    if (away < 60) text = "just now";
    else if (away < 3600) text = relative.format(Math.round(seconds / 60), "minute");
    else if (away < 86400) text = relative.format(Math.round(seconds / 3600), "hour");
    else if (away < 7 * 86400) text = relative.format(daysAway(date), "day");
    else text = date.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
    element.textContent = text;
    element.title = date.toLocaleString();
  }
}

function formatSize(bytes) {
  for (const [scale, unit] of [[1e9, "GB"], [1e6, "MB"], [1e3, "kB"]]) {
    if (bytes >= scale) {
      const value = bytes / scale;
      const digits = value >= 99.95 ? 0 : 1;
      const options = { minimumFractionDigits: digits, maximumFractionDigits: digits };
      return `${value.toLocaleString("en", options)} ${unit}`;
    }
  }
  return `${bytes} B`;
}

// ---- Live parts ----

// Changes `old` into `fresh` while keeping the nodes, so that focus, scroll position, text
// selection, open lists and half-made choices survive.
function morph(old, fresh) {
  if (old.nodeType !== fresh.nodeType || old.nodeName !== fresh.nodeName) {
    old.replaceWith(fresh);
    return;
  }
  if (old.nodeType !== Node.ELEMENT_NODE) {
    if (old.nodeValue !== fresh.nodeValue) old.nodeValue = fresh.nodeValue;
    return;
  }
  const wasChecked = old.defaultChecked;
  const defaultOption = (select) => [...select.options].findIndex((o) => o.defaultSelected);
  const wasSelected = old.nodeName === "SELECT" ? defaultOption(old) : -1;
  for (const { name } of [...old.attributes]) {
    if (name !== "open" && !fresh.hasAttribute(name)) old.removeAttribute(name);
  }
  for (const { name, value } of [...fresh.attributes]) {
    if (name !== "open" && old.getAttribute(name) !== value) old.setAttribute(name, value);
  }
  const keyOf = (node) => node.nodeType === Node.ELEMENT_NODE ? node.dataset.key || node.id : "";
  const keyed = new Map();
  for (const child of old.childNodes) if (keyOf(child)) keyed.set(keyOf(child), child);
  let position = old.firstChild;
  for (const next of [...fresh.childNodes]) {
    const key = keyOf(next);
    let match = key ? keyed.get(key) : null;
    if (key) keyed.delete(key);
    else if (position && !keyOf(position)) match = position;
    if (!match) {
      old.insertBefore(next, position);
      continue;
    }
    if (match === position) position = position.nextSibling;
    else old.insertBefore(match, position);
    morph(match, next);
  }
  while (position) {
    const after = position.nextSibling;
    position.remove();
    position = after;
  }
  if (old.type === "checkbox" && wasChecked !== fresh.defaultChecked) old.checked = fresh.defaultChecked;
  if (old.nodeName === "SELECT" && wasSelected !== defaultOption(fresh)) {
    old.selectedIndex = Math.max(0, defaultOption(fresh));
  }
}

let refreshes = 0;
let jobsRunning = 0;
let timer;

async function refresh() {
  if (!$("[data-live]")) return;
  const mine = ++refreshes;
  let response;
  try {
    response = await fetch(location.href, { headers: { Accept: "text/html" } });
  } catch {
    return;
  }
  const text = await response.text();
  if (mine !== refreshes) return;
  if (response.redirected) {
    const target = new URL(response.url);
    if (target.pathname !== location.pathname) { location.assign(response.url); return; }
    history.replaceState(null, "", response.url);
  }
  const fresh = new DOMParser().parseFromString(text, "text/html");
  localise(fresh);
  const focused = document.activeElement;
  for (const region of $$("[data-live]")) {
    const next = fresh.getElementById(region.id);
    if (next) morph(region, next);
  }
  if (focused && focused !== document.activeElement && focused.isConnected) {
    focused.focus({ preventScroll: true });
  }
  updatePicked();
}

function schedule() {
  clearTimeout(timer);
  const active = jobsRunning > 0 || $("#summary")?.hasAttribute("data-active");
  const delay = document.hidden ? 30000 : active ? 2000 : 15000;
  timer = setTimeout(async () => { await refresh(); schedule(); }, delay);
}

async function changed() {
  await refresh();
  schedule();
}

const pause = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds));

async function followJob(job, name) {
  jobsRunning += 1;
  schedule();
  try {
    while (job.status === "queued" || job.status === "running") {
      await pause(700);
      job = await api("GET", `/jobs/${job.id}`);
    }
    if (job.status === "failed") toast(`${name} failed. ${job.message || ""}`, true);
    else toast(`${name} finished.`);
  } catch (error) {
    toast(error.message, true);
  } finally {
    jobsRunning -= 1;
    await changed();
  }
}

// ---- Adding models ----

let previewRound = 0;

function setPreviewInAddress(id) {
  const address = new URL(location.href);
  if (id) address.searchParams.set("preview", id);
  else address.searchParams.delete("preview");
  history.replaceState(null, "", address);
}

async function showPreview(id) {
  const section = $("#preview");
  const response = await fetch(`/previews/${id}/fragment`, { headers: { Accept: "text/html" } });
  if (!response.ok) throw new Error("The preview is gone. Paste the names again.");
  section.innerHTML = await response.text();
  updateTotals();
}

async function followPreview(id) {
  const mine = ++previewRound;
  await showPreview(id);
  let preview = await api("GET", `/previews/${id}`);
  while (preview.job.status === "queued" || preview.job.status === "running") {
    const line = $("#preview [data-progress]");
    const { done, total } = preview.job;
    if (line) line.textContent = total ? `Looking up ${done + 1} of ${total}…` : "Looking up…";
    await pause(500);
    if (mine !== previewRound) return;
    preview = await api("GET", `/previews/${id}`);
  }
  if (mine === previewRound) await showPreview(id);
}

function discardPreview() {
  previewRound += 1;
  $("#preview").innerHTML = "";
  setPreviewInAddress(null);
}

function updateTotals() {
  const form = $("#preview form[data-form=add]");
  if (!form) return;
  let total = 0;
  let included = 0;
  for (const repo of $$("fieldset.repo[data-repo]", form)) {
    const include = $("[data-include]", repo);
    if (!include) continue;
    const files = $$("[data-file]", repo);
    const size = files.filter((f) => f.checked).reduce((sum, f) => sum + Number(f.dataset.size), 0);
    $("[data-repo-size]", repo).textContent = formatSize(size);
    for (const quant of $$("[data-quant-pick]", repo)) {
      const parts = files.filter((f) => f.dataset.fileQuant === quant.value);
      quant.checked = parts.length > 0 && parts.every((f) => f.checked);
      quant.indeterminate = !quant.checked && parts.some((f) => f.checked);
    }
    repo.classList.toggle("excluded", !include.checked);
    if (include.checked) { total += size; included += 1; }
  }
  const out = $("[data-total]", form);
  if (!out) return;
  out.textContent = formatSize(total);
  const over = [];
  if (form.dataset.free !== "" && total > Number(form.dataset.free)) over.push("the free space on disk");
  if (form.dataset.quotaLeft !== "" && total > Number(form.dataset.quotaLeft)) over.push("the quota");
  const warning = $("[data-over]", form);
  warning.hidden = over.length === 0;
  warning.textContent = `This is more than ${over.join(" and ")}. What does not fit waits until there is space.`;
  const button = $("[data-download]", form);
  button.disabled = included === 0;
  button.textContent = total === 0 && included > 0 ? "Add without downloading" : "Download";
}

// Vision, draft and engram files go with the model files, as on the server: the first model file
// that is ticked brings them, and they go with the last one. An engram file also goes while a ticked
// model file holds a table that is as good.
function tickCompanions(repo) {
  const weights = $$("[data-weights]", repo);
  const follow = (selector, key, wanted) => {
    const had = repo.dataset[key] ?? String(wanted((f) => f.defaultChecked));
    const has = String(wanted((f) => f.checked));
    repo.dataset[key] = has;
    if (has !== had) for (const file of $$(selector, repo)) file.checked = has === "true";
  };
  follow("[data-companion]", "wantsCompanions", (ticked) => weights.some(ticked));
  follow("[data-engram]", "wantsEngram", (ticked) =>
    weights.some(ticked) && !weights.some((f) => "hasEngram" in f.dataset && ticked(f)));
}

// Choosing something to keep from a model means adding the model.
function include(control) {
  if (control.checked) $("[data-include]", control.closest("fieldset")).checked = true;
}

async function addModels(form, button) {
  const items = [];
  for (const repo of $$("fieldset.repo[data-repo]", form)) {
    if (!$("[data-include]", repo)?.checked) continue;
    const item = { repo_id: repo.dataset.repo, priority: $("[data-priority]", repo).value };
    const files = $$("[data-file]", repo);
    // Only a changed choice is sent, so that untouched models keep following their quant lists.
    if (files.some((f) => f.checked !== f.defaultChecked)) {
      item.selected = files.filter((f) => f.checked).map((f) => f.value);
    }
    items.push(item);
  }
  await run(button, async () => {
    const result = await api("POST", "/models", { preview_id: Number(form.dataset.previewId), items });
    const count = result.items.length;
    discardPreview();
    $("#refs").value = "";
    toast(count === 1 ? "Added 1 model." : `Added ${count} models.`);
    await changed();
  }, form);
}

// ---- Quant tables and folders ----

const choiceIn = (cell) => {
  const choice = $("select", cell).value;
  return choice === "other" ? $("input", cell).value : choice;
};

const readChoices = (row) => $$("[data-choice]", row).map(choiceIn).filter(Boolean);

const readDefaults = (form) => $$("[data-quant-rows] tr", form).map(readChoices).filter((row) => row.length);

const readPreferences = (form) =>
  Object.fromEntries($$("[data-preference]", form).map((row) => [row.dataset.preference, readChoices(row)]));

function numberRows(body) {
  $$("tr", body).forEach((row, index) => {
    const name = `Row ${index + 1}`;
    $("[data-row-number]", row).textContent = index + 1;
    $("[data-action=row-remove]", row).setAttribute("aria-label", `Remove row ${index + 1}`);
    for (const cell of $$("[data-choice]", row)) {
      $("select", cell).setAttribute("aria-label", `${name}, ${cell.dataset.label}`);
      $("input", cell).setAttribute("aria-label", `${name}, ${cell.dataset.label}, other quant`);
    }
  });
}

let folderField;

// As the container sees it, such as /models/llm.
const fullPath = (path) => $("#folder-dialog").dataset.share + (path && "/" + path);

async function openFolder(path) {
  const dialog = $("#folder-dialog");
  let folder;
  showError(dialog, "");
  try {
    folder = await api("GET", "/folders?path=" + encodeURIComponent(path));
  } catch (error) {
    // The saved folder may be gone. Start from the top in that case.
    if (path) return openFolder("");
    showError(dialog, error.message);
    return;
  }
  dialog.dataset.path = folder.path;
  $("[data-folder-path]", dialog).textContent = fullPath(folder.path);
  const rows = $("[data-folder-rows]", dialog);
  rows.replaceChildren();
  const entries = folder.folders.map((f) => [f.name, f.path]);
  if (folder.parent !== null) entries.unshift(["Up one level", folder.parent]);
  for (const [name, target] of entries) {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.action = "open-folder";
    button.dataset.path = target;
    button.textContent = name;
    item.append(button);
    rows.append(item);
  }
  if (!folder.folders.length) {
    const item = document.createElement("li");
    item.className = "none";
    item.textContent = "No subfolders here.";
    rows.append(item);
  }
  if (!folder.writable) showError(dialog, "The app cannot write to this folder. Choose another one.");
  $("[data-action=use-folder]", dialog).disabled = !folder.writable;
}

const chosenFolder = (form) => $("[data-folder-field]", form).dataset.folder;

const bytes = (input) => Math.round(Number(input.value) * 1e9);

function quota(form) {
  if (form.elements.unlimited.checked) return null;
  if (form.elements.quota.value === "") throw new Error("Enter a quota or tick No limit.");
  return bytes(form.elements.quota);
}

const DAY_SETS = { every: [0, 1, 2, 3, 4, 5, 6], weekdays: [0, 1, 2, 3, 4], weekends: [5, 6] };

// Shows only the fields that the chosen kind of speed limit needs.
function showSpeedFields(form) {
  const mode = form.elements.speed_mode.value;
  for (const part of $$("[data-speed-for]", form)) {
    part.hidden = !part.dataset.speedFor.split(" ").includes(mode);
  }
  $("[data-speed-days]", form).hidden = mode !== "schedule" || form.elements.speed_days.value !== "chosen";
}

function readSpeed(form) {
  const { speed_mode, speed, speed_other, speed_days, speed_start, speed_end } = form.elements;
  const mbps = (input) => (input.value === "" ? null : Number(input.value));
  if (speed_mode.value === "never") return { speed_limit_mbps: null, speed_window: null };
  if (speed_mode.value === "always") {
    if (speed.value === "") throw new Error("Enter a speed limit in Mbps.");
    return { speed_limit_mbps: mbps(speed), speed_window: null };
  }
  if (speed.value === "" && speed_other.value === "") throw new Error("Enter a speed limit in Mbps.");
  if (!speed_start.value || !speed_end.value) throw new Error("Enter when the speed limit starts and ends.");
  const days = DAY_SETS[speed_days.value]
    || $$("[name=speed_day]:checked", form).map((box) => Number(box.value));
  if (!days.length) throw new Error("Choose at least one day for the speed limit.");
  return {
    speed_limit_mbps: mbps(speed_other),
    speed_window: {
      days, start: speed_start.value.slice(0, 5), end: speed_end.value.slice(0, 5), limit_mbps: mbps(speed),
    },
  };
}

async function saveSettings(patch) {
  await api("PATCH", "/settings", patch);
  toast("Saved.");
  await changed();
}

// ---- Forms ----

const forms = {
  async login(form) {
    await api("POST", "/session", { password: form.elements.password.value });
    location.assign(form.dataset.next);
  },
  async setup(form) {
    const patch = {
      folder: chosenFolder(form),
      default_quants: readDefaults(form),
      ...readPreferences(form),
      quota_bytes: quota(form),
      setup_complete: true,
    };
    if (!patch.default_quants.length) throw new Error("Choose at least one quant.");
    await api("PATCH", "/settings", patch);
    location.assign("/models");
  },
  async preview(form) {
    const refs = form.elements.refs.value.split("\n").map((line) => line.trim()).filter(Boolean);
    if (!refs.length) throw new Error("Paste at least one name or URL.");
    const preview = await api("POST", "/previews", { refs });
    setPreviewInAddress(preview.id);
    // Not awaited: the form can be used again while the lookup runs.
    followPreview(preview.id).catch((error) => toast(error.message, true));
  },
  async block(form) {
    await api("POST", `/models/${form.dataset.model}/blocks`, { pattern: form.elements.pattern.value });
    form.reset();
    await changed();
  },
  folder: (form) => saveSettings({ folder: chosenFolder(form) }),
  defaults(form) {
    return saveSettings({
      default_quants: readDefaults(form),
      ...readPreferences(form),
      include_loras: form.elements.include_loras.checked,
    });
  },
  schedules(form) {
    const patch = {};
    for (const set of $$("[data-schedule]", form)) {
      patch[set.dataset.schedule] = {
        every: $("[name=every]", set).value,
        weekday: Number($("[name=weekday]", set).value),
        time: $("[name=time]", set).value.slice(0, 5),
      };
    }
    return saveSettings(patch);
  },
  limits(form) {
    return saveSettings({
      parallel_downloads: Number(form.elements.parallel_downloads.value),
      ...readSpeed(form),
      quota_bytes: quota(form),
      reserve_bytes: bytes(form.elements.reserve),
    });
  },
  async sharing(form) {
    const allowed = form.elements.allowed.value.split("\n").map((line) => line.trim()).filter(Boolean);
    const saved = await api("PATCH", "/sharing", { allowed, enabled: form.elements.enabled.checked });
    form.elements.allowed.value = saved.allowed.join("\n");
    toast("Saved.");
    await changed();
  },
  async key(form) {
    const made = await api("POST", "/sharing/keys", { name: form.elements.name.value });
    const shown = $("[data-new-key]");
    $("[data-key-name]", shown).textContent = made.name;
    $("[data-key-text]", shown).textContent = made.key;
    shown.hidden = false;
    form.reset();
    await changed();
  },
  async token(form) {
    await saveSettings({ hf_token: form.elements.hf_token.value });
    location.reload();
  },
};

document.addEventListener("submit", (event) => {
  const form = event.target;
  if (form.hasAttribute("data-filters")) {
    event.preventDefault();
    const query = new URLSearchParams([...new FormData(form)].filter(([, value]) => value !== ""));
    const keep = new URLSearchParams(location.search).get("preview");
    if (keep) query.set("preview", keep);
    location.assign(form.getAttribute("action") + (query.size ? "?" + query : ""));
    return;
  }
  event.preventDefault();
  const button = event.submitter || $("button.primary, button:not([type=button])", form);
  if (form.dataset.form === "add") addModels(form, button);
  else run(button, () => forms[form.dataset.form](form), form);
});

// ---- Buttons ----

const post = (path, body) => async () => {
  await api("POST", path, body);
  await changed();
};
const modelOf = (element) => element.closest("[data-model]").dataset.model;
const GONE = "No longer available at the source. If you delete it, you cannot download it again.";

const actions = {
  "close-dialog": (button) => button.closest("dialog").close(),
  logout: async (button) => {
    await run(button, async () => {
      await api("DELETE", "/session");
      location.assign("/login");
    });
  },
  "discard-preview": discardPreview,
  "sync-all": (button) => run(button, async () => followJob(await api("POST", "/syncs", {}), "Sync")),
  "sync-selected": (button) => run(button, async () => {
    const ids = $$("[data-pick]:checked").map((box) => Number(box.value));
    await followJob(await api("POST", "/syncs", { model_ids: ids }), "Sync");
  }).then(updatePicked),
  "sync-one": (button) => run(button, async () => {
    const ids = [Number(button.dataset.model)];
    await followJob(await api("POST", "/syncs", { model_ids: ids }), "Sync");
  }),
  "accept-upstream": (button) => {
    const model = modelOf(button);
    ask({
      title: "Accept the new repo?",
      text: "The repo now under this name is not the one you added. Accepting it lets its files " +
        "replace your copies as they are downloaded.",
      button: "Accept",
      work: async () => followJobSoon(await api("POST", `/models/${model}/accept-upstream`), "Sync"),
    });
  },
  "remove-model": () => {
    const facts = $("#model-facts").dataset;
    const model = $("#model-state").dataset.model;
    ask({
      title: "Remove model?",
      text: `Stop mirroring ${facts.repo}. If you keep the files, they stay in the folder and are ` +
        "listed under Untracked in Settings. So do files you changed or put there yourself, even if " +
        "you delete the rest.",
      warning: "gone" in facts ? "Some of it is no longer available at the source. " +
        "Deleted files cannot be downloaded again." : "",
      option: `Also delete files (frees up to ${facts.freed})`,
      button: "Remove model",
      danger: true,
      work: async (alsoDelete) => {
        await api("DELETE", `/models/${model}?delete_files=${alsoDelete}`);
        location.assign("/models");
      },
    });
  },
  "delete-quant": (button) => {
    const model = modelOf(button);
    const { quant, freed } = button.dataset;
    ask({
      title: `Delete ${quant}?`,
      text: `Frees ${freed}. The quant is also unticked.`,
      warning: "gone" in button.dataset ? GONE : "",
      option: "Don't download these files again",
      button: "Delete",
      danger: true,
      work: async (block) => {
        await post(`/models/${model}/deletions`, { quant, block })();
      },
    });
  },
  "delete-file": (button) => {
    const model = modelOf(button);
    const { id, path, freed } = button.dataset;
    ask({
      title: "Delete file?",
      text: `${path}\nFrees ${freed}.`,
      warning: "gone" in button.dataset ? GONE : "",
      option: "Don't download again",
      checked: true,
      button: "Delete",
      danger: true,
      work: async (block) => {
        await post(`/models/${model}/deletions`, { file_ids: [Number(id)], block })();
      },
    });
  },
  resolve: (button) => run(button, post(`/models/${modelOf(button)}/resolutions`, {
    file_ids: button.dataset.ids.split(",").map(Number),
    action: button.dataset.how,
  })),
  overwrite: (button) => {
    const model = modelOf(button);
    const ids = button.dataset.ids.split(",").map(Number);
    ask({
      title: "Download the upstream version?",
      text: "What was changed in the local file is lost.",
      button: "Overwrite",
      danger: true,
      work: post(`/models/${model}/resolutions`, { file_ids: ids, action: "download" }),
    });
  },
  "block-files": (button) => {
    const model = modelOf(button);
    return run(button, async () => {
      for (const pattern of JSON.parse(button.dataset.paths)) {
        try {
          await api("POST", `/models/${model}/blocks`, { pattern });
        } catch (error) {
          if (error.code !== "conflict") throw error;
        }
      }
      toast("Added to the block list.");
      await changed();
    });
  },
  unblock: (button) => run(button, async () => {
    await api("DELETE", `/models/${modelOf(button)}/blocks/${button.dataset.id}`);
    await changed();
  }),
  unit: (button) => run(button, post(`/downloads/${button.dataset.unit}/actions`, { action: button.dataset.do })),
  "cancel-unit": (button) => {
    const { unit, labelText } = button.dataset;
    ask({
      title: `Cancel ${labelText}?`,
      text: "The partial download is removed. A later sync may queue it again. " +
        "Untick it on the model page to stop that.",
      button: "Cancel download",
      danger: true,
      work: post(`/downloads/${unit}/actions`, { action: "cancel" }),
    });
  },
  "model-downloads": (button) => run(button,
    post(`/models/${modelOf(button)}/downloads/actions`, { action: button.dataset.do })),
  "cancel-model": (button) => {
    const model = modelOf(button);
    ask({
      title: "Cancel all downloads?",
      text: `All downloads of ${button.dataset.repo} are cancelled and their partial files removed.`,
      button: "Cancel downloads",
      danger: true,
      work: post(`/models/${model}/downloads/actions`, { action: "cancel" }),
    });
  },
  rescan: (button) => run(button, async () => followJob(await api("POST", "/rescans"), "Rescan")),
  adopt: (button) => run(button, async () =>
    followJob(await api("POST", "/untracked/adopt", { path: button.dataset.path }), "Adopting")),
  "delete-untracked": (button) => {
    const { path, freed } = button.dataset;
    ask({
      title: "Delete this folder's files?",
      text: `${path}\nFrees ${freed}.`,
      warning: "The app no longer knows whether these files can be downloaded again.",
      button: "Delete",
      danger: true,
      work: post("/untracked/delete", { path }),
    });
  },
  "remove-token": (button) => run(button, async () => {
    await api("PATCH", "/settings", { hf_token: null });
    location.reload();
  }),
  "delete-key": (button) => {
    const { id, name } = button.dataset;
    ask({
      title: `Delete the key ${name}?`,
      text: "Machines that use it cannot download any more. Other keys keep working.",
      button: "Delete key",
      danger: true,
      work: async () => {
        await api("DELETE", `/sharing/keys/${id}`);
        await changed();
      },
    });
  },
  "row-add": (button) => {
    const form = button.closest("form");
    const row = $("[data-row-template]", form).content.firstElementChild.cloneNode(true);
    const body = $("[data-quant-rows]", form);
    body.append(row);
    numberRows(body);
    $("select", row).focus();
  },
  "row-remove": (button) => {
    const form = button.closest("form");
    button.closest("tr").remove();
    numberRows($("[data-quant-rows]", form));
    $("[data-action=row-add]", form).focus();
  },
  "pick-folder": async (button) => {
    folderField = button.closest("[data-folder-field]");
    $("#folder-dialog").showModal();
    await openFolder(folderField.dataset.folder);
  },
  "open-folder": (button) => openFolder(button.dataset.path),
  "use-folder": (button) => {
    const dialog = button.closest("dialog");
    folderField.dataset.folder = dialog.dataset.path;
    $("[data-folder-name]", folderField).textContent = fullPath(dialog.dataset.path);
    dialog.close();
  },
};

// A dialog closes when its request is accepted; the job is followed in the background.
function followJobSoon(job, name) {
  followJob(job, name);
}

document.addEventListener("click", (event) => {
  const button = event.target.closest("[data-action]");
  if (button) actions[button.dataset.action](button);
});

// ---- Choices that take effect at once ----

function updatePicked() {
  const boxes = $$("[data-pick]");
  const count = boxes.filter((box) => box.checked).length;
  const button = $("[data-action=sync-selected]");
  if (button) {
    button.disabled = count === 0;
    button.textContent = count ? `Sync selected (${count})` : "Sync selected";
  }
  const all = $("[data-select-all]");
  if (all) {
    all.checked = count > 0 && count === boxes.length;
    all.indeterminate = count > 0 && count < boxes.length;
  }
}

// The control already shows the new value. Put the old one back if the server says no.
async function apply(control, method, path, body) {
  try {
    await api(method, path, body);
  } catch (error) {
    toast(error.message, true);
    if (control.type === "checkbox") control.checked = control.defaultChecked;
    else control.selectedIndex = Math.max(0, [...control.options].findIndex((o) => o.defaultSelected));
    return;
  }
  await changed();
}

document.addEventListener("change", (event) => {
  const control = event.target;
  const data = control.dataset;
  const form = control.closest("form");
  if (form?.hasAttribute("data-filters")) {
    if (control.nodeName === "SELECT") form.requestSubmit();
  } else if ("selectAll" in data) {
    for (const box of $$("[data-pick]")) box.checked = control.checked;
    updatePicked();
  } else if ("pick" in data) {
    updatePicked();
  } else if ("quantToggle" in data) {
    const patch = { [control.checked ? "add_quants" : "remove_quants"]: [data.quantToggle] };
    apply(control, "PATCH", `/models/${modelOf(control)}/selection`, patch);
  } else if ("fileToggle" in data) {
    const patch = { [control.checked ? "select_files" : "deselect_files"]: [Number(data.fileToggle)] };
    apply(control, "PATCH", `/models/${modelOf(control)}/selection`, patch);
  } else if ("categoryOf" in data) {
    const body = { category: control.value || null };
    apply(control, "PATCH", `/models/${modelOf(control)}/files/${data.categoryOf}`, body);
  } else if ("priorityOf" in data) {
    apply(control, "PATCH", `/models/${data.priorityOf}`, { priority: control.value });
  } else if ("quantChoice" in data) {
    const input = $("input", control.parentElement);
    input.hidden = input.disabled = control.value !== "other";
    if (!input.hidden) input.focus();
  } else if ("quantPick" in data) {
    for (const file of $$("[data-file]", control.closest("fieldset"))) {
      if (file.dataset.fileQuant === control.value) file.checked = control.checked;
    }
    tickCompanions(control.closest("fieldset"));
    include(control);
    updateTotals();
  } else if ("file" in data) {
    if ("weights" in data) tickCompanions(control.closest("fieldset"));
    include(control);
    updateTotals();
  } else if ("include" in data) {
    updateTotals();
  } else if (control.name === "every") {
    $("[data-weekday]", control.closest("fieldset")).hidden = control.value === "day";
  } else if (control.name === "speed_mode" || control.name === "speed_days") {
    showSpeedFields(form);
  } else if (control.name === "quota") {
    control.form.elements.unlimited.checked = control.value === "";
  }
});

document.addEventListener("visibilitychange", () => {
  if (document.hidden) schedule();
  else changed();
});

for (const part of $$("[data-speed]")) showSpeedFields(part.closest("form"));
localise(document);
updatePicked();
updateTotals();
const pending = $("#preview[data-pending]");
if (pending) followPreview(pending.dataset.preview).catch((error) => toast(error.message, true));
if ($("[data-live]")) schedule();
