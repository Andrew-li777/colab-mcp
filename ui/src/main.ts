import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
  type McpUiHostContext,
} from '@modelcontextprotocol/ext-apps';

interface CellPreview {
  index: number;
  id: string;
  cell_type: string;
  source: string;
  has_outputs: boolean;
  output_preview: string;
}

interface StatusSnapshot {
  status_code: number;
  status: string;
  connected: boolean;
  ws_host?: string;
  ws_port?: number | null;
  cell_count?: number | null;
  unlocked_tools?: string[];
  cells?: CellPreview[];
  warning?: string;
}

interface ActionResponse {
  ok?: boolean;
  error?: string;
  error_code?: string;
  remediation?: string;
  gpu_output?: string;
  cell_id?: string;
  manual_token?: string;
  notebook_url?: string;
  data?: Record<string, unknown>;
  state?: StatusSnapshot;
  jobs?: JobInfo[];
  log_tail?: string;
  name?: string;
  status?: string;
  exit_code?: number | null;
}

interface JobInfo {
  name: string;
  pid?: number | null;
  cwd?: string;
  command?: string;
  log_path?: string;
  status: string;
  exit_code?: number | null;
}

interface CloudRuntimeSpec {
  eligible?: boolean;
  key?: {
    variant?: string;
    accelerator?: string;
    shape?: string;
  };
  runtimeSpec?: {
    variant?: string;
    accelerator?: string;
    shape?: string;
  };
}

interface CloudRuntime {
  name: string;
  runtimeSpec?: {
    variant?: string;
    accelerator?: string;
    shape?: string;
  };
  connectionInfo?: {
    url?: string;
    expireTime?: string;
  };
}

let currentState: StatusSnapshot | null = null;
let gpuResult: { cell_id?: string; output: string } | null = null;
let manualConnectInfo: { manual_token: string; notebook_url: string } | null = null;
let notebookUrlInput = '';
let selectedAccelerator = 'T4';
let cloudRuntimes: CloudRuntime[] = [];
let cloudSpecs: CloudRuntimeSpec[] = [];
let cloudSubscriptionTier: string | null = null;
let cloudAuthRemediation: string | null = null;
let jobsList: JobInfo[] = [];
let selectedJobLog: { name: string; status: string; exit_code?: number | null; tail: string } | null = null;
let bannerState: { kind: 'info' | 'error'; text: string } | null = null;
let busyAction: string | null = null;
let lastUpdated = '';
let canSendMessage = false;
let hasReceivedInitialResult = false;

const root = document.getElementById('root')!;
const app = new App({ name: 'Google Colab Panel', version: '1.1.0' }, {});

function applyHostContext(ctx: McpUiHostContext | undefined): void {
  if (!ctx) return;
  if (ctx.theme) {
    applyDocumentTheme(ctx.theme);
  }
  if (ctx.styles?.variables) {
    applyHostStyleVariables(ctx.styles.variables);
  }
}

function nowTimeLabel(): string {
  return new Date().toLocaleTimeString('zh-CN', { hour12: false });
}

function isStatusSnapshot(val: unknown): val is StatusSnapshot {
  if (!val || typeof val !== 'object') return false;
  const obj = val as Record<string, unknown>;
  return typeof obj.status_code === 'number' && typeof obj.connected === 'boolean';
}

function extractTextContent(result: { content?: Array<{ type?: string; text?: string }> }): string {
  if (!Array.isArray(result.content)) return '';
  return result.content
    .filter((block) => block && block.type === 'text' && typeof block.text === 'string')
    .map((block) => block.text as string)
    .join('\n');
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function copyText(text: string, label: string): Promise<void> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
    }
    bannerState = { kind: 'info', text: `已复制${label}到剪贴板。` };
  } catch {
    bannerState = { kind: 'error', text: `自动复制失败，请手动选中复制${label}。` };
  }
  render();
}

function render(): void {
  root.replaceChildren();

  const state = currentState;
  const isBusy = busyAction !== null;
  const connected = Boolean(state?.connected);

  // 1. Header & Connection Card
  const headerCard = el('section', 'card');
  const headerRow = el('div', 'header-row');
  const titleWrap = el('div', 'title-wrap');
  titleWrap.appendChild(el('h1', 'title', 'Google Colab 控制台'));

  const badgeClass = !state
    ? 'badge disconnected'
    : state.status_code === 200
      ? 'badge connected'
      : state.status_code >= 500 && state.status_code !== 503
        ? 'badge error'
        : 'badge disconnected';
  const badgeText = state ? `${state.status_code} ${state.status}` : '初始化中...';
  titleWrap.appendChild(el('span', badgeClass, badgeText));
  headerRow.appendChild(titleWrap);

  if (lastUpdated) {
    headerRow.appendChild(el('span', 'muted', `更新于 ${lastUpdated}`));
  }
  headerCard.appendChild(headerRow);

  const metaGrid = el('div', 'meta-grid');
  const wsEndpoint =
    state?.ws_port != null
      ? `ws://${state.ws_host ?? '127.0.0.1'}:${state.ws_port}`
      : '未监听';
  const metaItems: Array<[string, string]> = [
    ['WebSocket 端口', wsEndpoint],
    ['单元格数', state?.cell_count != null ? String(state.cell_count) : '-'],
    ['已解锁工具', String(state?.unlocked_tools?.length ?? 0)],
  ];
  for (const [label, value] of metaItems) {
    const item = el('div', 'meta-item');
    item.appendChild(el('div', 'meta-label', label));
    item.appendChild(el('div', 'meta-value', value));
    metaGrid.appendChild(item);
  }
  headerCard.appendChild(metaGrid);

  // Optional Notebook URL input
  const urlRow = el('div', 'input-row');
  const urlInput = el('input', 'text-input');
  urlInput.type = 'url';
  urlInput.value = notebookUrlInput;
  urlInput.placeholder = '可选：粘贴已有 Colab Notebook URL（留空新建空白页）';
  urlInput.disabled = isBusy;
  urlInput.addEventListener('input', () => {
    notebookUrlInput = urlInput.value;
  });
  urlRow.appendChild(urlInput);
  headerCard.appendChild(urlRow);

  // Action buttons
  const actionsRow = el('div', 'actions-row');

  const connectBtn = el(
    'button',
    'btn btn-primary',
    busyAction === 'connect'
      ? '等待浏览器握手...'
      : connected
        ? '重新连接 / 打开指定页'
        : '连接 / 打开 Colab',
  );
  connectBtn.type = 'button';
  connectBtn.disabled = isBusy;
  connectBtn.addEventListener('click', () => {
    void handleConnect();
  });
  actionsRow.appendChild(connectBtn);

  const manualBtn = el(
    'button',
    'btn',
    busyAction === 'prepare' ? '生成中...' : '获取手动连接 Token',
  );
  manualBtn.type = 'button';
  manualBtn.disabled = isBusy;
  manualBtn.addEventListener('click', () => {
    void handlePrepareManualToken();
  });
  actionsRow.appendChild(manualBtn);

  const refreshBtn = el(
    'button',
    'btn',
    busyAction === 'refresh' ? '刷新中...' : '刷新状态',
  );
  refreshBtn.type = 'button';
  refreshBtn.disabled = isBusy;
  refreshBtn.addEventListener('click', () => {
    void refreshState();
  });
  actionsRow.appendChild(refreshBtn);

  const gpuBtn = el(
    'button',
    'btn',
    busyAction === 'gpu' ? '检测中...' : '检测显卡 (nvidia-smi)',
  );
  gpuBtn.type = 'button';
  gpuBtn.disabled = isBusy || !connected;
  gpuBtn.addEventListener('click', () => {
    void handleCheckGpu();
  });
  actionsRow.appendChild(gpuBtn);

  if (canSendMessage) {
    const sendStatusBtn = el('button', 'btn', '发送状态到对话');
    sendStatusBtn.type = 'button';
    sendStatusBtn.disabled = isBusy || !state;
    sendStatusBtn.addEventListener('click', () => {
      void sendPromptToChat(
        `当前 Colab MCP 状态：${state?.status_code} ${state?.status}，WebSocket 端口：${state?.ws_port ?? '无'}，单元格数：${state?.cell_count ?? '未知'}。`,
      );
    });
    actionsRow.appendChild(sendStatusBtn);
  }
  headerCard.appendChild(actionsRow);

  if (manualConnectInfo) {
    const box = el('div', 'token-box');
    const row = el('div', 'token-row');
    row.appendChild(el('span', 'muted', '粘贴到已打开的 Colab 页面「MCP 代理令牌」输入框：'));
    const copyBtn = el('button', 'btn btn-sm', '复制 Token');
    copyBtn.type = 'button';
    copyBtn.addEventListener('click', () => {
      void copyText(manualConnectInfo!.manual_token, '连接 Token');
    });
    row.appendChild(copyBtn);
    box.appendChild(row);
    box.appendChild(el('div', 'token-code', manualConnectInfo.manual_token));
    headerCard.appendChild(box);
  }

  if (state?.unlocked_tools && state.unlocked_tools.length > 0) {
    const chips = el('div', 'tools-chips');
    for (const toolName of state.unlocked_tools) {
      chips.appendChild(el('span', 'tool-chip', toolName));
    }
    headerCard.appendChild(chips);
  }
  root.appendChild(headerCard);

  // 2. Banner
  const activeBanner =
    bannerState ?? (state?.warning ? { kind: 'error' as const, text: state.warning } : null);
  if (activeBanner) {
    root.appendChild(el('div', `banner ${activeBanner.kind}`, activeBanner.text));
  }

  // 3. GPU Check Result Card
  if (gpuResult) {
    const gpuCard = el('section', 'card');
    const gpuHeader = el('div', 'section-header');
    gpuHeader.appendChild(
      el(
        'h2',
        'section-title',
        gpuResult.cell_id ? `GPU 检测结果 (Cell: ${gpuResult.cell_id})` : 'GPU 检测结果',
      ),
    );
    if (canSendMessage) {
      const sendGpuBtn = el('button', 'btn btn-sm', '发给对话');
      sendGpuBtn.type = 'button';
      sendGpuBtn.disabled = isBusy;
      sendGpuBtn.addEventListener('click', () => {
        void sendPromptToChat(
          `请查看 Colab nvidia-smi 输出（Cell ID: ${gpuResult?.cell_id ?? '未知'}）：\n\`\`\`\n${gpuResult?.output ?? ''}\n\`\`\``,
        );
      });
      gpuHeader.appendChild(sendGpuBtn);
    }
    gpuCard.appendChild(gpuHeader);
    gpuCard.appendChild(el('pre', 'gpu-pre', gpuResult.output || '(无输出)'));
    root.appendChild(gpuCard);
  }

  // 4. Cloud Runtime / GPU Card (Tier 2 - Official Colab API)
  const cloudCard = el('section', 'card');
  const cloudHeader = el('div', 'section-header');
  cloudHeader.appendChild(el('h2', 'section-title', '云端 GPU / Runtime 管理 (官方 API)'));
  cloudHeader.appendChild(
    el(
      'span',
      'muted',
      cloudSubscriptionTier
        ? `colaboratory.googleapis.com · ${cloudSubscriptionTier}`
        : 'colaboratory.googleapis.com',
    ),
  );
  cloudCard.appendChild(cloudHeader);

  const cloudControls = el('div', 'input-row');
  const accSelect = el('select', 'select-input');
  accSelect.disabled = isBusy;
  for (const [val, label] of [
    ['T4', 'GPU: T4'],
    ['L4', 'GPU: L4'],
    ['G4', 'GPU: G4'],
    ['A100', 'GPU: A100'],
    ['V5E1', 'TPU: v5e-1'],
    ['V6E1', 'TPU: v6e-1'],
    ['NONE', 'CPU (NONE)'],
  ]) {
    const opt = el('option', undefined, label);
    opt.value = val;
    if (val === selectedAccelerator) opt.selected = true;
    accSelect.appendChild(opt);
  }
  accSelect.addEventListener('change', () => {
    selectedAccelerator = accSelect.value;
  });
  cloudControls.appendChild(accSelect);

  const listCloudBtn = el(
    'button',
    'btn',
    busyAction === 'cloud-list' ? '查询中...' : '查询云端 Runtime',
  );
  listCloudBtn.type = 'button';
  listCloudBtn.disabled = isBusy;
  listCloudBtn.addEventListener('click', () => {
    void handleListCloudRuntimes();
  });
  cloudControls.appendChild(listCloudBtn);

  const createCloudBtn = el(
    'button',
    'btn btn-primary',
    busyAction === 'cloud-create' ? '创建中...' : '创建 Runtime',
  );
  createCloudBtn.type = 'button';
  createCloudBtn.disabled = isBusy;
  createCloudBtn.addEventListener('click', () => {
    void handleCreateCloudRuntime();
  });
  cloudControls.appendChild(createCloudBtn);
  cloudCard.appendChild(cloudControls);

  if (cloudAuthRemediation) {
    const authWarn = el('div', 'banner error');
    authWarn.style.marginTop = '8px';
    authWarn.appendChild(
      el(
        'div',
        undefined,
        '当前 ADC 缺少 colaboratory 授权范围，请在终端运行以下命令重新登录后重试：',
      ),
    );
    authWarn.appendChild(el('pre', 'code-pre', cloudAuthRemediation));
    const copyCmdBtn = el('button', 'btn btn-sm', '复制授权命令');
    copyCmdBtn.type = 'button';
    copyCmdBtn.addEventListener('click', () => {
      void copyText(cloudAuthRemediation!, '授权命令');
    });
    authWarn.appendChild(copyCmdBtn);
    cloudCard.appendChild(authWarn);
  }

  if (cloudSpecs.length > 0) {
    const specsChips = el('div', 'tools-chips');
    for (const s of cloudSpecs) {
      const rs = s.runtimeSpec ?? s.key;
      if (!rs) continue;
      const base =
        rs.accelerator && rs.accelerator !== 'NONE'
          ? rs.accelerator
          : rs.variant === 'VARIANT_CPU'
            ? 'CPU'
            : (rs.variant ?? '?');
      const shapeSuffix = rs.shape === 'SHAPE_HIGHMEM' ? ' High-RAM' : '';
      const text = `${base}${shapeSuffix} (${s.eligible ? '可用' : '不可用'})`;
      specsChips.appendChild(el('span', 'tool-chip', text));
    }
    cloudCard.appendChild(specsChips);
  }

  if (cloudRuntimes.length > 0) {
    const rtList = el('div', 'items-list');
    rtList.style.marginTop = '8px';
    for (const rt of cloudRuntimes) {
      const item = el('div', 'item-card');
      const top = el('div', 'cell-top');
      const meta = el('div', 'cell-meta');
      meta.appendChild(
        el(
          'span',
          'pill-tag ok',
          rt.runtimeSpec?.accelerator ?? rt.runtimeSpec?.variant ?? 'RUNTIME',
        ),
      );
      meta.appendChild(el('span', undefined, rt.name));
      top.appendChild(meta);

      const delBtn = el('button', 'btn btn-sm btn-danger', '释放');
      delBtn.type = 'button';
      delBtn.disabled = isBusy;
      delBtn.addEventListener('click', () => {
        void handleDeleteCloudRuntime(rt.name);
      });
      top.appendChild(delBtn);
      item.appendChild(top);
      rtList.appendChild(item);
    }
    cloudCard.appendChild(rtList);
  }
  root.appendChild(cloudCard);

  // 5. Background Jobs Card
  const jobsCard = el('section', 'card');
  const jobsHeader = el('div', 'section-header');
  jobsHeader.appendChild(el('h2', 'section-title', `后台任务 (${jobsList.length})`));
  const refreshJobsBtn = el(
    'button',
    'btn btn-sm',
    busyAction === 'jobs-list' ? '刷新中...' : '刷新任务',
  );
  refreshJobsBtn.type = 'button';
  refreshJobsBtn.disabled = isBusy || !connected;
  refreshJobsBtn.addEventListener('click', () => {
    void handleListJobs();
  });
  jobsHeader.appendChild(refreshJobsBtn);
  jobsCard.appendChild(jobsHeader);

  if (!connected) {
    jobsCard.appendChild(el('div', 'empty-state', '连接 Colab 后可查看或停止后台训练任务。'));
  } else if (jobsList.length === 0) {
    jobsCard.appendChild(el('div', 'empty-state', '暂无后台任务（可通过 /colab 启动长任务）。'));
  } else {
    const jList = el('div', 'items-list');
    for (const job of jobsList) {
      const item = el('div', 'item-card');
      const top = el('div', 'cell-top');
      const meta = el('div', 'cell-meta');
      const tagClass =
        job.status === 'running'
          ? 'pill-tag warn'
          : job.status === 'completed'
            ? 'pill-tag ok'
            : 'pill-tag err';
      meta.appendChild(el('span', tagClass, job.status));
      meta.appendChild(el('span', undefined, job.name));
      if (job.pid != null) meta.appendChild(el('span', undefined, `PID:${job.pid}`));
      top.appendChild(meta);

      const acts = el('div', 'cell-actions');
      const logBtn = el('button', 'btn btn-sm', '查看日志');
      logBtn.type = 'button';
      logBtn.disabled = isBusy;
      logBtn.addEventListener('click', () => {
        void handlePollJob(job.name);
      });
      acts.appendChild(logBtn);

      if (job.status === 'running') {
        const stopBtn = el('button', 'btn btn-sm btn-danger', '停止');
        stopBtn.type = 'button';
        stopBtn.disabled = isBusy;
        stopBtn.addEventListener('click', () => {
          void handleStopJob(job.name);
        });
        acts.appendChild(stopBtn);
      }
      top.appendChild(acts);
      item.appendChild(top);
      if (job.command) {
        item.appendChild(el('pre', 'code-pre', job.command));
      }
      jList.appendChild(item);
    }
    jobsCard.appendChild(jList);
  }

  if (selectedJobLog) {
    const logWrap = el('div', 'token-box');
    logWrap.appendChild(
      el(
        'div',
        'muted',
        `任务 ${selectedJobLog.name} (${selectedJobLog.status}${selectedJobLog.exit_code != null ? `, exit=${selectedJobLog.exit_code}` : ''}) 最新日志：`,
      ),
    );
    logWrap.appendChild(el('pre', 'output-pre', selectedJobLog.tail || '(暂无日志输出)'));
    jobsCard.appendChild(logWrap);
  }
  root.appendChild(jobsCard);

  // 6. Cells List Card
  const cellsCard = el('section', 'card');
  const cellsHeader = el('div', 'section-header');
  const cells = state?.cells ?? [];
  cellsHeader.appendChild(el('h2', 'section-title', `Notebook 单元格 (${cells.length})`));
  if (!connected) {
    cellsHeader.appendChild(el('span', 'muted', '连接 Colab 后可查看和运行单元格'));
  }
  cellsCard.appendChild(cellsHeader);

  if (!connected) {
    cellsCard.appendChild(
      el(
        'div',
        'empty-state',
        '尚未连接到 Google Colab 浏览器会话。点击上方「连接 / 打开 Colab」或获取手动 Token 挂载已有标签页。',
      ),
    );
  } else if (cells.length === 0) {
    cellsCard.appendChild(el('div', 'empty-state', '当前 Notebook 暂无单元格。'));
  } else {
    const list = el('div', 'cells-list');
    for (const cell of cells) {
      const card = el('div', 'cell-card');
      const top = el('div', 'cell-top');
      const meta = el('div', 'cell-meta');
      meta.appendChild(el('span', 'pill-tag', cell.cell_type));
      meta.appendChild(el('span', undefined, `#${cell.index}`));
      meta.appendChild(el('span', undefined, `ID: ${cell.id || '-'}`));
      top.appendChild(meta);

      const cellActions = el('div', 'cell-actions');
      if (cell.cell_type === 'code' && cell.id) {
        const isRunningThis = busyAction === `run:${cell.id}`;
        const runBtn = el('button', 'btn btn-sm', isRunningThis ? '运行中...' : '运行');
        runBtn.type = 'button';
        runBtn.disabled = isBusy;
        runBtn.addEventListener('click', () => {
          void handleRunCell(cell.id);
        });
        cellActions.appendChild(runBtn);
      }
      if (canSendMessage) {
        const askBtn = el('button', 'btn btn-sm', '发给对话');
        askBtn.type = 'button';
        askBtn.disabled = isBusy;
        askBtn.addEventListener('click', () => {
          const outSection = cell.output_preview
            ? `\n输出：\n\`\`\`\n${cell.output_preview.slice(0, 1500)}\n\`\`\``
            : '';
          void sendPromptToChat(
            `请帮我处理 Colab 中的单元格 #${cell.index}（类型：${cell.cell_type}，ID：${cell.id}）：\n\`\`\`\n${cell.source.slice(0, 1500)}\n\`\`\`${outSection}`,
          );
        });
        cellActions.appendChild(askBtn);
      }
      top.appendChild(cellActions);
      card.appendChild(top);
      card.appendChild(el('pre', 'code-pre', cell.source ? cell.source : '(空单元格)'));
      if (cell.output_preview) {
        card.appendChild(el('pre', 'output-pre', cell.output_preview));
      }
      list.appendChild(card);
    }
    cellsCard.appendChild(list);
  }
  root.appendChild(cellsCard);
}

async function refreshState(): Promise<void> {
  busyAction = 'refresh';
  bannerState = null;
  render();
  try {
    const res = await app.callServerTool({
      name: 'colab_panel_get_state',
      arguments: {},
    });
    if (res.isError) {
      bannerState = { kind: 'error', text: extractTextContent(res) || '刷新状态失败' };
    } else if (isStatusSnapshot(res.structuredContent)) {
      currentState = res.structuredContent;
      lastUpdated = nowTimeLabel();
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `刷新失败: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleConnect(): Promise<void> {
  busyAction = 'connect';
  const trimmedUrl = notebookUrlInput.trim();
  const forceReopen = Boolean(currentState?.connected && trimmedUrl);
  bannerState = {
    kind: 'info',
    text: '正在打开 Google Colab 并等待浏览器握手（最长等待 60 秒）...',
  };
  render();
  try {
    const args: Record<string, unknown> = {};
    if (trimmedUrl) args.notebook_url = trimmedUrl;
    if (forceReopen) args.force_reopen = true;

    const res = await app.callServerTool(
      { name: 'open_colab_browser_connection', arguments: args },
      { timeout: 75000 },
    );
    const text = extractTextContent(res).trim().toLowerCase();
    const succeeded =
      text === 'true' ||
      (res.structuredContent as { result?: boolean } | undefined)?.result === true;

    const stateRes = await app.callServerTool({
      name: 'colab_panel_get_state',
      arguments: {},
    });
    if (isStatusSnapshot(stateRes.structuredContent)) {
      currentState = stateRes.structuredContent;
      lastUpdated = nowTimeLabel();
    }

    if (res.isError) {
      bannerState = { kind: 'error', text: extractTextContent(res) || '连接失败' };
    } else if (succeeded || currentState?.connected) {
      manualConnectInfo = null;
      bannerState = { kind: 'info', text: 'Colab 浏览器连接成功 (200 CONNECTED)。' };
    } else {
      bannerState = {
        kind: 'error',
        text: '等待浏览器连接超时，请确认已在弹出的 Colab 页面授权连接。',
      };
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `连接异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handlePrepareManualToken(): Promise<void> {
  busyAction = 'prepare';
  bannerState = null;
  render();
  try {
    const args: Record<string, unknown> = {};
    if (notebookUrlInput.trim()) args.notebook_url = notebookUrlInput.trim();
    const res = await app.callServerTool({
      name: 'prepare_colab_browser_connection',
      arguments: args,
    });
    const payload = res.structuredContent as ActionResponse | undefined;
    if (res.isError || payload?.ok === false || !payload?.manual_token) {
      bannerState = {
        kind: 'error',
        text: payload?.error || extractTextContent(res) || '生成手动连接 Token 失败',
      };
    } else {
      manualConnectInfo = {
        manual_token: payload.manual_token,
        notebook_url: payload.notebook_url ?? '',
      };
      bannerState = {
        kind: 'info',
        text: '已生成手动连接 Token，可粘贴到已开显卡的 Colab 页面中连接。',
      };
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `生成失败: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

function formatSubscriptionTier(raw?: string): string | null {
  if (!raw) return null;
  if (raw === 'SUBSCRIPTION_TIER_PRO') return 'PRO';
  if (raw === 'SUBSCRIPTION_TIER_PRO_PLUS') return 'PRO+';
  if (raw === 'SUBSCRIPTION_TIER_NONE') return 'FREE';
  return raw;
}

async function handleListCloudRuntimes(): Promise<void> {
  busyAction = 'cloud-list';
  bannerState = null;
  cloudAuthRemediation = null;
  render();
  try {
    const [rtRes, specRes, subRes] = await Promise.all([
      app.callServerTool({ name: 'list_colab_runtimes', arguments: {} }),
      app.callServerTool({ name: 'list_colab_runtime_specs', arguments: {} }),
      app.callServerTool({ name: 'get_colab_subscription', arguments: {} }),
    ]);
    const rtPayload = rtRes.structuredContent as ActionResponse | undefined;
    const specPayload = specRes.structuredContent as ActionResponse | undefined;
    const subPayload = subRes.structuredContent as ActionResponse | undefined;

    const failed = [rtPayload, specPayload, subPayload].find((p) => p?.ok === false);
    const errRes = [rtRes, specRes, subRes].find((r) => r.isError);
    if (failed || errRes) {
      if (failed?.remediation) cloudAuthRemediation = failed.remediation;
      bannerState = {
        kind: 'error',
        text: failed?.error || (errRes ? extractTextContent(errRes) : '') || '查询云端 Runtime 失败',
      };
      return;
    }

    const rts = (rtPayload?.data as { runtimes?: CloudRuntime[] } | undefined)?.runtimes;
    cloudRuntimes = Array.isArray(rts) ? rts : [];
    const specs = (specPayload?.data as { runtimeSpecs?: CloudRuntimeSpec[] } | undefined)
      ?.runtimeSpecs;
    cloudSpecs = Array.isArray(specs) ? specs : [];
    const subTierRaw = (subPayload?.data as { tier?: string } | undefined)?.tier;
    cloudSubscriptionTier = formatSubscriptionTier(subTierRaw);

    const tierPrefix = cloudSubscriptionTier ? `订阅：${cloudSubscriptionTier} · ` : '';
    bannerState = {
      kind: 'info',
      text: `已获取云端 Runtime：${tierPrefix}当前运行中 ${cloudRuntimes.length} 个。`,
    };
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `查询异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleCreateCloudRuntime(): Promise<void> {
  busyAction = 'cloud-create';
  bannerState = { kind: 'info', text: `正在向 Colab 申请 ${selectedAccelerator} Runtime...` };
  cloudAuthRemediation = null;
  render();
  try {
    const res = await app.callServerTool(
      {
        name: 'create_colab_runtime',
        arguments: { accelerator: selectedAccelerator },
      },
      { timeout: 95000 },
    );
    const payload = res.structuredContent as ActionResponse | undefined;
    if (res.isError || payload?.ok === false) {
      if (payload?.remediation) cloudAuthRemediation = payload.remediation;
      bannerState = {
        kind: 'error',
        text: payload?.error || extractTextContent(res) || '创建 Runtime 失败',
      };
    } else {
      bannerState = { kind: 'info', text: `已成功创建 ${selectedAccelerator} Runtime。` };
      const listRes = await app.callServerTool({
        name: 'list_colab_runtimes',
        arguments: {},
      });
      const listPayload = listRes.structuredContent as ActionResponse | undefined;
      const rts = (listPayload?.data as { runtimes?: CloudRuntime[] } | undefined)?.runtimes;
      if (Array.isArray(rts)) cloudRuntimes = rts;
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `创建异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleDeleteCloudRuntime(name: string): Promise<void> {
  busyAction = 'cloud-delete';
  bannerState = { kind: 'info', text: `正在释放 ${name}...` };
  render();
  try {
    const res = await app.callServerTool({
      name: 'delete_colab_runtime',
      arguments: { name, allow_missing: true },
    });
    const payload = res.structuredContent as ActionResponse | undefined;
    if (res.isError || payload?.ok === false) {
      bannerState = { kind: 'error', text: payload?.error || '释放 Runtime 失败' };
    } else {
      cloudRuntimes = cloudRuntimes.filter((r) => r.name !== name);
      bannerState = { kind: 'info', text: `已释放 ${name}。` };
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `释放异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleListJobs(): Promise<void> {
  busyAction = 'jobs-list';
  bannerState = null;
  render();
  try {
    const res = await app.callServerTool({ name: 'list_colab_jobs', arguments: {} });
    const payload = res.structuredContent as ActionResponse | undefined;
    if (res.isError || payload?.ok === false) {
      bannerState = {
        kind: 'error',
        text: payload?.error || extractTextContent(res) || '获取任务列表失败',
      };
    } else {
      jobsList = Array.isArray(payload?.jobs) ? payload.jobs : [];
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `获取任务异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handlePollJob(name: string): Promise<void> {
  busyAction = `job-poll:${name}`;
  bannerState = null;
  render();
  try {
    const res = await app.callServerTool({
      name: 'poll_colab_job',
      arguments: { name, tail_lines: 100 },
    });
    const payload = res.structuredContent as ActionResponse | undefined;
    if (res.isError || payload?.ok === false) {
      bannerState = { kind: 'error', text: payload?.error || '获取日志失败' };
    } else {
      selectedJobLog = {
        name,
        status: payload?.status ?? 'unknown',
        exit_code: payload?.exit_code,
        tail: payload?.log_tail ?? '',
      };
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `日志查询异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleStopJob(name: string): Promise<void> {
  busyAction = `job-stop:${name}`;
  bannerState = { kind: 'info', text: `正在停止任务 ${name}...` };
  render();
  try {
    const res = await app.callServerTool({
      name: 'stop_colab_job',
      arguments: { name, force: false },
    });
    const payload = res.structuredContent as ActionResponse | undefined;
    if (res.isError || payload?.ok === false) {
      bannerState = { kind: 'error', text: payload?.error || '停止任务失败' };
    } else {
      bannerState = { kind: 'info', text: `已向任务 ${name} 发送停止信号。` };
      const listRes = await app.callServerTool({ name: 'list_colab_jobs', arguments: {} });
      const listPayload = listRes.structuredContent as ActionResponse | undefined;
      if (Array.isArray(listPayload?.jobs)) jobsList = listPayload.jobs;
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `停止任务异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleRunCell(cellId: string): Promise<void> {
  busyAction = `run:${cellId}`;
  bannerState = { kind: 'info', text: `正在运行单元格 ${cellId}...` };
  render();
  try {
    const res = await app.callServerTool(
      { name: 'colab_panel_run_cell', arguments: { cell_id: cellId } },
      { timeout: 60000 },
    );
    const payload = res.structuredContent as ActionResponse | undefined;
    if (payload?.state && isStatusSnapshot(payload.state)) {
      currentState = payload.state;
      lastUpdated = nowTimeLabel();
    }
    if (res.isError || payload?.ok === false) {
      bannerState = {
        kind: 'error',
        text: payload?.error || extractTextContent(res) || `单元格 ${cellId} 执行失败`,
      };
    } else {
      bannerState = { kind: 'info', text: `单元格 ${cellId} 执行完成。` };
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `执行异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleCheckGpu(): Promise<void> {
  busyAction = 'gpu';
  bannerState = { kind: 'info', text: '正在插入并运行 !nvidia-smi 检测显卡...' };
  render();
  try {
    const res = await app.callServerTool(
      { name: 'colab_panel_check_gpu', arguments: {} },
      { timeout: 60000 },
    );
    const payload = res.structuredContent as ActionResponse | undefined;
    if (payload?.state && isStatusSnapshot(payload.state)) {
      currentState = payload.state;
      lastUpdated = nowTimeLabel();
    }
    if (res.isError || payload?.ok === false) {
      bannerState = {
        kind: 'error',
        text: payload?.error || extractTextContent(res) || 'GPU 检测失败',
      };
    } else {
      gpuResult = {
        cell_id: payload?.cell_id,
        output: payload?.gpu_output ?? extractTextContent(res),
      };
      bannerState = { kind: 'info', text: 'GPU 检测完成。' };
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `GPU 检测异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function sendPromptToChat(text: string): Promise<void> {
  if (!canSendMessage) return;
  try {
    const res = await app.sendMessage({
      role: 'user',
      content: [{ type: 'text', text }],
    });
    if (res.isError) {
      bannerState = { kind: 'error', text: '发送到对话被宿主拒绝。' };
      render();
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `发送失败: ${err instanceof Error ? err.message : String(err)}`,
    };
    render();
  }
}

// Register lifecycle handlers BEFORE connect() so no initial notification is missed.
app.ontoolinput = () => {
  if (!currentState) {
    bannerState = { kind: 'info', text: '正在加载 Colab 状态...' };
    render();
  }
};

app.ontoolresult = (params) => {
  hasReceivedInitialResult = true;
  if (isStatusSnapshot(params.structuredContent)) {
    currentState = params.structuredContent;
    lastUpdated = nowTimeLabel();
    bannerState = null;
  } else if (params.isError) {
    bannerState = {
      kind: 'error',
      text: extractTextContent(params) || '获取状态失败',
    };
  }
  render();
};

app.ontoolcancelled = (params) => {
  busyAction = null;
  bannerState = {
    kind: 'error',
    text: params.reason ? `操作已取消: ${params.reason}` : '操作已取消',
  };
  render();
};

app.onhostcontextchanged = (ctx) => {
  applyHostContext(ctx);
};

async function init(): Promise<void> {
  render();
  await app.connect();
  applyHostContext(app.getHostContext());
  const caps = app.getHostCapabilities();
  canSendMessage = Boolean(caps?.message);
  render();
  if (!hasReceivedInitialResult) {
    await refreshState();
  }
}

void init().catch((err) => {
  bannerState = {
    kind: 'error',
    text: `MCP App 初始化失败: ${err instanceof Error ? err.message : String(err)}`,
  };
  render();
});
