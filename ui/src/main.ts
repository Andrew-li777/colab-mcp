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

interface BrowserSessionSummary {
  session_id: string;
  label: string;
  notebook_url: string;
  connected: boolean;
  status_code: number;
  status: string;
  ws_host: string;
  ws_port: number | null;
  is_active: boolean;
  is_primary: boolean;
}

interface StatusSnapshot {
  status_code: number;
  status: string;
  connected: boolean;
  session_id?: string;
  active_session_id?: string;
  browser_sessions?: BrowserSessionSummary[];
  allowed_dirs?: string[];
  ws_host?: string;
  ws_port?: number | null;
  cell_count?: number | null;
  unlocked_tools?: string[];
  cells?: CellPreview[];
  warning?: string;
}

interface RemoteFileEntry {
  name: string;
  path: string;
  type: string;
  size?: number | null;
  last_modified?: string | null;
}

interface CloudSessionEntry {
  name: string;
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
  session_id?: string;
  active_session_id?: string;
  local_path?: string;
  remote_path?: string;
  size?: number;
  sha256?: string;
  cell_count?: number;
  inserted_cells?: number;
  files?: RemoteFileEntry[];
  session?: string;
  execution_id?: string;
  text?: string;
  stdout?: string;
  stderr?: string;
  result?: unknown;
  execution_error?: unknown;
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

interface HardwareMeta {
  displayName: string;
  shortName: string;
  vramStd: string;
  vramHighMem?: string;
  vramShortStd: string;
  vramShortHighMem?: string;
  arch: string;
  perf: string;
  cuHint: string;
  tier: number;
}

interface NormalizedSpecItem {
  specKey: string;
  variant: string;
  accelerator: string;
  shape: string;
  eligible: boolean | null;
}

const DEFAULT_SPEC_KEY = 'VARIANT_GPU|T4|SHAPE_STANDARD';

const HARDWARE_META: Record<string, HardwareMeta> = {
  H100: {
    displayName: 'H100',
    shortName: 'H100',
    vramStd: '80GB HBM3',
    vramShortStd: '80GB',
    arch: 'Hopper',
    perf: '~989 TFLOPS BF16',
    cuHint: '极高 (~15+ CU/h)',
    tier: 10,
  },
  G4: {
    displayName: 'G4 (RTX PRO 6000)',
    shortName: 'G4',
    vramStd: '96GB GDDR7',
    vramShortStd: '96GB',
    arch: 'Blackwell',
    perf: '~500 TFLOPS BF16',
    cuHint: '高 (~8.8 CU/h)',
    tier: 20,
  },
  A100: {
    displayName: 'A100',
    shortName: 'A100',
    vramStd: '40GB HBM2e',
    vramHighMem: '80GB HBM2e',
    vramShortStd: '40GB',
    vramShortHighMem: '80GB',
    arch: 'Ampere',
    perf: '~312 TFLOPS BF16',
    cuHint: '中高 (~5–9 CU/h)',
    tier: 30,
  },
  L4: {
    displayName: 'L4',
    shortName: 'L4',
    vramStd: '24GB GDDR6',
    vramShortStd: '24GB',
    arch: 'Ada Lovelace',
    perf: '~121 TFLOPS BF16',
    cuHint: '中 (~4–5 CU/h)',
    tier: 40,
  },
  T4: {
    displayName: 'T4',
    shortName: 'T4',
    vramStd: '16GB GDDR6',
    vramShortStd: '16GB',
    arch: 'Turing',
    perf: '~65 TFLOPS FP16 (无原生BF16)',
    cuHint: '低 (~1–2 CU/h)',
    tier: 50,
  },
  V6E1: {
    displayName: 'TPU v6e-1 (Trillium)',
    shortName: 'v6e-1',
    vramStd: '32GB HBM',
    vramShortStd: '32GB',
    arch: 'TPU v6e',
    perf: '~918 TFLOPS BF16',
    cuHint: '按需动态计费',
    tier: 110,
  },
  V5E1: {
    displayName: 'TPU v5e-1',
    shortName: 'v5e-1',
    vramStd: '16GB HBM',
    vramShortStd: '16GB',
    arch: 'TPU v5e',
    perf: '~197 TFLOPS BF16',
    cuHint: '按需动态计费',
    tier: 120,
  },
  NONE: {
    displayName: 'CPU',
    shortName: 'CPU',
    vramStd: '无显存 · 标准内存',
    vramHighMem: '无显存 · 高内存',
    vramShortStd: 'Std',
    vramShortHighMem: 'High-RAM',
    arch: 'x86_64',
    perf: '通用计算',
    cuHint: '极低',
    tier: 200,
  },
};

const DEFAULT_CLOUD_SPECS: NormalizedSpecItem[] = [
  { specKey: 'VARIANT_GPU|H100|SHAPE_STANDARD', variant: 'VARIANT_GPU', accelerator: 'H100', shape: 'SHAPE_STANDARD', eligible: null },
  { specKey: 'VARIANT_GPU|G4|SHAPE_STANDARD', variant: 'VARIANT_GPU', accelerator: 'G4', shape: 'SHAPE_STANDARD', eligible: null },
  { specKey: 'VARIANT_GPU|A100|SHAPE_HIGHMEM', variant: 'VARIANT_GPU', accelerator: 'A100', shape: 'SHAPE_HIGHMEM', eligible: null },
  { specKey: 'VARIANT_GPU|A100|SHAPE_STANDARD', variant: 'VARIANT_GPU', accelerator: 'A100', shape: 'SHAPE_STANDARD', eligible: null },
  { specKey: 'VARIANT_GPU|L4|SHAPE_STANDARD', variant: 'VARIANT_GPU', accelerator: 'L4', shape: 'SHAPE_STANDARD', eligible: null },
  { specKey: 'VARIANT_GPU|T4|SHAPE_HIGHMEM', variant: 'VARIANT_GPU', accelerator: 'T4', shape: 'SHAPE_HIGHMEM', eligible: null },
  { specKey: 'VARIANT_GPU|T4|SHAPE_STANDARD', variant: 'VARIANT_GPU', accelerator: 'T4', shape: 'SHAPE_STANDARD', eligible: null },
  { specKey: 'VARIANT_TPU|V6E1|SHAPE_STANDARD', variant: 'VARIANT_TPU', accelerator: 'V6E1', shape: 'SHAPE_STANDARD', eligible: null },
  { specKey: 'VARIANT_TPU|V5E1|SHAPE_STANDARD', variant: 'VARIANT_TPU', accelerator: 'V5E1', shape: 'SHAPE_STANDARD', eligible: null },
  { specKey: 'VARIANT_CPU|NONE|SHAPE_HIGHMEM', variant: 'VARIANT_CPU', accelerator: 'NONE', shape: 'SHAPE_HIGHMEM', eligible: null },
  { specKey: 'VARIANT_CPU|NONE|SHAPE_STANDARD', variant: 'VARIANT_CPU', accelerator: 'NONE', shape: 'SHAPE_STANDARD', eligible: null },
];

let currentState: StatusSnapshot | null = null;
let gpuResult: { cell_id?: string; output: string } | null = null;
let manualConnectInfo: { manual_token: string; notebook_url: string } | null = null;
let notebookUrlInput = '';
let selectedSpecKey = DEFAULT_SPEC_KEY;
let cloudRuntimes: CloudRuntime[] = [];
let cloudSpecs: CloudRuntimeSpec[] = [];
let cloudSubscriptionTier: string | null = null;
let cloudAuthRemediation: string | null = null;
let jobsList: JobInfo[] = [];
let selectedJobLog: { name: string; status: string; exit_code?: number | null; tail: string } | null = null;
let jobNameInput = '';
let jobCommandInput = '';
let jobCwdInput = '/content';

let selectedHeadlessRuntime = '';
let headlessSessions: CloudSessionEntry[] = [];
let selectedHeadlessSession = '';
let headlessCodeInput = '!nvidia-smi\nimport torch\nprint("CUDA:", torch.cuda.is_available())';
let headlessExecOutput: { ok: boolean; session?: string | null; text: string } | null = null;

let targetChannel = 'browser';
let filesTab: 'transfer' | 'browse' | 'ipynb' = 'transfer';
let transferLocalPath = 'D:\\project\\gemini\\colab-mcp\\';
let transferRemotePath = '/content/';
let transferOverwrite = false;
let browseDirPath = '/content';
let remoteFilesList: RemoteFileEntry[] = [];
let ipynbLocalPath = 'D:\\project\\gemini\\colab-mcp\\notebook.ipynb';
let ipynbIncludeOutputs = true;
let ipynbReplaceExisting = false;

let bannerState: { kind: 'info' | 'error'; text: string } | null = null;
let busyAction: string | null = null;
let lastUpdated = '';
let canSendMessage = false;
let hasReceivedInitialResult = false;

function buildSpecKey(variant: string, accelerator: string, shape: string): string {
  return `${variant}|${accelerator}|${shape}`;
}

function specVariantRank(variant: string): number {
  if (variant === 'VARIANT_GPU') return 0;
  if (variant === 'VARIANT_TPU') return 1;
  if (variant === 'VARIANT_CPU') return 2;
  return 8;
}

function getNormalizedSpecs(): NormalizedSpecItem[] {
  if (cloudSpecs.length === 0) {
    return DEFAULT_CLOUD_SPECS;
  }
  const items: NormalizedSpecItem[] = [];
  for (const raw of cloudSpecs) {
    const rs = raw.runtimeSpec ?? raw.key;
    if (!rs) continue;
    const accelerator = String(rs.accelerator || 'NONE').toUpperCase();
    const variant = String(
      rs.variant || (accelerator === 'NONE' ? 'VARIANT_CPU' : 'VARIANT_GPU'),
    ).toUpperCase();
    const shape = String(rs.shape || 'SHAPE_STANDARD').toUpperCase();
    items.push({
      specKey: buildSpecKey(variant, accelerator, shape),
      variant,
      accelerator,
      shape,
      eligible: raw.eligible === true,
    });
  }
  items.sort((a, b) => {
    const vr = specVariantRank(a.variant) - specVariantRank(b.variant);
    if (vr !== 0) return vr;
    const trA = HARDWARE_META[a.accelerator]?.tier ?? 90;
    const trB = HARDWARE_META[b.accelerator]?.tier ?? 90;
    if (trA !== trB) return trA - trB;
    const srA = a.shape === 'SHAPE_HIGHMEM' ? 0 : 1;
    const srB = b.shape === 'SHAPE_HIGHMEM' ? 0 : 1;
    if (srA !== srB) return srA - srB;
    return a.accelerator.localeCompare(b.accelerator);
  });
  return items;
}

function resolveActiveSpec(specs: NormalizedSpecItem[]): NormalizedSpecItem {
  const exact = specs.find((s) => s.specKey === selectedSpecKey);
  if (exact && exact.eligible !== false) {
    return exact;
  }
  const fallback =
    specs.find((s) => s.specKey === DEFAULT_SPEC_KEY && s.eligible !== false) ??
    specs.find((s) => s.eligible === true) ??
    exact ??
    specs[0] ??
    DEFAULT_CLOUD_SPECS[6];
  selectedSpecKey = fallback.specKey;
  return fallback;
}

function formatSpecOptionLabel(item: NormalizedSpecItem): string {
  const meta = HARDWARE_META[item.accelerator];
  const isHighMem = item.shape === 'SHAPE_HIGHMEM';
  const name = meta ? meta.displayName : item.accelerator;
  const shapePrefix = isHighMem && item.accelerator !== 'NONE' ? ' High-RAM' : '';
  const vram = meta
    ? isHighMem && meta.vramHighMem
      ? meta.vramHighMem
      : meta.vramStd
    : item.shape === 'SHAPE_HIGHMEM'
      ? 'High-RAM'
      : 'Standard';
  const suffix = item.eligible === false ? ' [当前订阅不可用]' : '';
  return `${name}${shapePrefix} · ${vram}${suffix}`;
}

function formatSpecChipLabel(item: NormalizedSpecItem): string {
  const meta = HARDWARE_META[item.accelerator];
  const isHighMem = item.shape === 'SHAPE_HIGHMEM';
  const shortName = meta ? meta.shortName : item.accelerator;
  const shapeTag = isHighMem && item.accelerator !== 'NONE' ? ' High-RAM' : '';
  const memShort = meta
    ? isHighMem && meta.vramShortHighMem
      ? meta.vramShortHighMem
      : meta.vramShortStd
    : isHighMem
      ? 'High-RAM'
      : 'Std';
  const statusTag = item.eligible === false ? ' (无权限)' : '';
  return `${shortName}${shapeTag} · ${memShort}${statusTag}`;
}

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
    ['活跃会话', state?.active_session_id ?? 'default'],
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

  const browserSessions = state?.browser_sessions ?? [];
  if (browserSessions.length > 0) {
    const strip = el('div', 'session-strip');
    for (const sess of browserSessions) {
      const wrap = el('div', sess.is_active ? 'session-pill-wrap active' : 'session-pill-wrap');
      const btn = el('button', 'session-pill-btn');
      btn.type = 'button';
      btn.disabled = isBusy;
      const dot = el('span', sess.connected ? 'dot ok' : 'dot warn');
      btn.appendChild(dot);
      btn.appendChild(document.createTextNode(`${sess.session_id}${sess.ws_port ? ` :${sess.ws_port}` : ''}`));
      btn.addEventListener('click', () => {
        if (!sess.is_active) {
          void handleSwitchBrowserSession(sess.session_id);
        }
      });
      wrap.appendChild(btn);

      if (!sess.is_primary) {
        const closeBtn = el('button', 'session-pill-close', '×');
        closeBtn.type = 'button';
        closeBtn.title = `关闭会话 ${sess.session_id}`;
        closeBtn.disabled = isBusy;
        closeBtn.addEventListener('click', () => {
          void handleCloseBrowserSession(sess.session_id);
        });
        wrap.appendChild(closeBtn);
      }
      strip.appendChild(wrap);
    }
    const addSessBtn = el(
      'button',
      'btn btn-sm',
      busyAction === 'sess-open' ? '新建中...' : '+ 新建标签会话',
    );
    addSessBtn.type = 'button';
    addSessBtn.disabled = isBusy;
    addSessBtn.addEventListener('click', () => {
      void handleOpenNewBrowserSession();
    });
    strip.appendChild(addSessBtn);
    headerCard.appendChild(strip);
  }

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

  const orderedSpecs = getNormalizedSpecs();
  const activeSpec = resolveActiveSpec(orderedSpecs);
  const activeMeta = HARDWARE_META[activeSpec.accelerator];
  const activeVram = activeMeta
    ? activeSpec.shape === 'SHAPE_HIGHMEM' && activeMeta.vramHighMem
      ? activeMeta.vramHighMem
      : activeMeta.vramStd
    : '-';
  const activeShapeLabel = activeSpec.shape === 'SHAPE_HIGHMEM' ? 'High-RAM 高内存' : 'Standard 标准内存';

  const cloudControls = el('div', 'input-row');
  const accSelect = el('select', 'select-input select-full');
  accSelect.disabled = isBusy;

  const variantGroups: Array<[string, string]> = [
    ['VARIANT_GPU', 'NVIDIA GPU（按等级由高到低）'],
    ['VARIANT_TPU', 'Google TPU（按等级由高到低）'],
    ['VARIANT_CPU', 'CPU 通用运行时'],
  ];
  for (const [variantKey, groupLabel] of variantGroups) {
    const groupSpecs = orderedSpecs.filter((s) => s.variant === variantKey);
    if (groupSpecs.length === 0) continue;
    const og = document.createElement('optgroup');
    og.label = groupLabel;
    for (const item of groupSpecs) {
      const opt = el('option', undefined, formatSpecOptionLabel(item));
      opt.value = item.specKey;
      if (item.eligible === false) opt.disabled = true;
      if (item.specKey === activeSpec.specKey) opt.selected = true;
      og.appendChild(opt);
    }
    accSelect.appendChild(og);
  }
  const otherSpecs = orderedSpecs.filter(
    (s) => !variantGroups.some(([vk]) => vk === s.variant),
  );
  for (const item of otherSpecs) {
    const opt = el('option', undefined, formatSpecOptionLabel(item));
    opt.value = item.specKey;
    if (item.eligible === false) opt.disabled = true;
    if (item.specKey === activeSpec.specKey) opt.selected = true;
    accSelect.appendChild(opt);
  }

  accSelect.addEventListener('change', () => {
    selectedSpecKey = accSelect.value;
    render();
  });
  cloudControls.appendChild(accSelect);
  cloudCard.appendChild(cloudControls);

  const cloudActionsRow = el('div', 'actions-row');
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
  cloudActionsRow.appendChild(listCloudBtn);

  const createCloudBtn = el(
    'button',
    'btn btn-primary',
    busyAction === 'cloud-create' ? '创建中...' : '创建 Runtime',
  );
  createCloudBtn.type = 'button';
  createCloudBtn.disabled = isBusy || activeSpec.eligible === false;
  createCloudBtn.addEventListener('click', () => {
    void handleCreateCloudRuntime();
  });
  cloudActionsRow.appendChild(createCloudBtn);
  cloudCard.appendChild(cloudActionsRow);

  const detailCard = el('div', 'spec-detail');
  const detailGrid = el('div', 'spec-detail-grid');
  const detailItems: Array<[string, string]> = [
    ['显存 / HBM', activeVram],
    ['架构与算力', activeMeta ? `${activeMeta.arch} · ${activeMeta.perf}` : activeSpec.variant],
    ['内存形态', activeShapeLabel],
    ['估算消耗', activeMeta ? activeMeta.cuHint : '视实际机型而定'],
  ];
  for (const [k, v] of detailItems) {
    const cell = el('div', 'meta-item');
    cell.appendChild(el('div', 'meta-label', k));
    cell.appendChild(el('div', 'meta-value', v));
    detailGrid.appendChild(cell);
  }
  detailCard.appendChild(detailGrid);

  const availText =
    activeSpec.eligible === true
      ? `✅ 当前订阅（${cloudSubscriptionTier ?? '已授权'}）有权限申请；实际能否分配视 CU 余额与机房动态库存`
      : activeSpec.eligible === false
        ? '❌ 当前订阅暂未开放该机型（需升级更高档订阅）'
        : 'ℹ️ 显存与 CU 为参考值；点击「查询云端 Runtime」可验证当前账号权限';
  detailCard.appendChild(el('div', 'spec-detail-note', availText));
  cloudCard.appendChild(detailCard);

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
    for (const item of orderedSpecs) {
      const chipBtn = el('button', 'tool-chip tool-chip-btn', formatSpecChipLabel(item));
      chipBtn.type = 'button';
      if (item.eligible) {
        chipBtn.classList.add('eligible');
      } else {
        chipBtn.classList.add('ineligible');
        chipBtn.disabled = true;
      }
      if (item.specKey === activeSpec.specKey) {
        chipBtn.classList.add('active');
      }
      chipBtn.addEventListener('click', () => {
        selectedSpecKey = item.specKey;
        render();
      });
      specsChips.appendChild(chipBtn);
    }
    cloudCard.appendChild(specsChips);
  }

  if (cloudRuntimes.length > 0) {
    if (!selectedHeadlessRuntime || !cloudRuntimes.some((r) => r.name === selectedHeadlessRuntime)) {
      selectedHeadlessRuntime = cloudRuntimes[0].name;
    }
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

    // Headless Direct Cloud Jupyter Console (#1)
    const headlessPanel = el('div', 'sub-panel');
    const hHeader = el('div', 'section-header');
    hHeader.style.marginBottom = '0';
    hHeader.appendChild(el('h3', 'section-title', '无头直连云端内核（免浏览器 · 关标签不断）'));
    headlessPanel.appendChild(hHeader);

    const hSelectors = el('div', 'input-row');
    hSelectors.style.marginTop = '0';
    const rtSel = el('select', 'select-input');
    rtSel.disabled = isBusy;
    for (const rt of cloudRuntimes) {
      const opt = el(
        'option',
        undefined,
        `${rt.runtimeSpec?.accelerator ?? 'RUNTIME'} (${rt.name.split('/').pop()})`,
      );
      opt.value = rt.name;
      if (rt.name === selectedHeadlessRuntime) opt.selected = true;
      rtSel.appendChild(opt);
    }
    rtSel.addEventListener('change', () => {
      selectedHeadlessRuntime = rtSel.value;
      selectedHeadlessSession = '';
      headlessSessions = [];
      render();
    });
    hSelectors.appendChild(rtSel);

    const sessSel = el('select', 'select-input');
    sessSel.disabled = isBusy;
    const autoOpt = el('option', undefined, '自动新建 Session');
    autoOpt.value = '';
    if (!selectedHeadlessSession) autoOpt.selected = true;
    sessSel.appendChild(autoOpt);
    for (const s of headlessSessions) {
      const opt = el('option', undefined, s.name.split('/sessions/').pop() ?? s.name);
      opt.value = s.name;
      if (s.name === selectedHeadlessSession) opt.selected = true;
      sessSel.appendChild(opt);
    }
    sessSel.addEventListener('change', () => {
      selectedHeadlessSession = sessSel.value;
      render();
    });
    hSelectors.appendChild(sessSel);
    headlessPanel.appendChild(hSelectors);

    const hSessBtns = el('div', 'actions-row');
    hSessBtns.style.marginTop = '0';
    const listSessBtn = el(
      'button',
      'btn btn-sm',
      busyAction === 'headless-sess-list' ? '查询中...' : '刷新 Session',
    );
    listSessBtn.type = 'button';
    listSessBtn.disabled = isBusy;
    listSessBtn.addEventListener('click', () => {
      void handleListHeadlessSessions();
    });
    hSessBtns.appendChild(listSessBtn);

    const newSessBtn = el(
      'button',
      'btn btn-sm',
      busyAction === 'headless-sess-create' ? '创建中...' : '新建 Session',
    );
    newSessBtn.type = 'button';
    newSessBtn.disabled = isBusy;
    newSessBtn.addEventListener('click', () => {
      void handleCreateHeadlessSession();
    });
    hSessBtns.appendChild(newSessBtn);

    if (selectedHeadlessSession) {
      const delSessBtn = el('button', 'btn btn-sm btn-danger', '关闭当前 Session');
      delSessBtn.type = 'button';
      delSessBtn.disabled = isBusy;
      delSessBtn.addEventListener('click', () => {
        void handleDeleteHeadlessSession(selectedHeadlessSession);
      });
      hSessBtns.appendChild(delSessBtn);
    }
    headlessPanel.appendChild(hSessBtns);

    const codeTa = el('textarea', 'textarea-input');
    codeTa.value = headlessCodeInput;
    codeTa.placeholder = '输入要在云端 Runtime 无头执行的 Python / !shell 代码...';
    codeTa.disabled = isBusy;
    codeTa.addEventListener('input', () => {
      headlessCodeInput = codeTa.value;
    });
    headlessPanel.appendChild(codeTa);

    const hExecRow = el('div', 'actions-row');
    hExecRow.style.marginTop = '0';
    const runHeadlessBtn = el(
      'button',
      'btn btn-primary btn-sm',
      busyAction === 'headless-exec' ? '云端执行中...' : '无头执行代码',
    );
    runHeadlessBtn.type = 'button';
    runHeadlessBtn.disabled = isBusy;
    runHeadlessBtn.addEventListener('click', () => {
      void handleExecuteHeadlessCode(headlessCodeInput);
    });
    hExecRow.appendChild(runHeadlessBtn);

    const hGpuBtn = el('button', 'btn btn-sm', '云端 nvidia-smi');
    hGpuBtn.type = 'button';
    hGpuBtn.disabled = isBusy;
    hGpuBtn.addEventListener('click', () => {
      void handleExecuteHeadlessCode('!nvidia-smi');
    });
    hExecRow.appendChild(hGpuBtn);
    headlessPanel.appendChild(hExecRow);

    if (headlessExecOutput) {
      const outBox = el('div', 'token-box');
      outBox.style.marginTop = '2px';
      outBox.appendChild(
        el(
          'div',
          'muted',
          `执行结果${headlessExecOutput.session ? ` (${headlessExecOutput.session.split('/sessions/').pop()})` : ''}:`,
        ),
      );
      outBox.appendChild(el('pre', 'output-pre', headlessExecOutput.text || '(无输出)'));
      headlessPanel.appendChild(outBox);
    }
    cloudCard.appendChild(headlessPanel);
  }
  root.appendChild(cloudCard);

  // Sync targetChannel if previous runtime disappeared
  if (targetChannel !== 'browser' && !cloudRuntimes.some((r) => r.name === targetChannel)) {
    targetChannel = 'browser';
  }
  const activeRuntimeTarget = targetChannel === 'browser' ? null : targetChannel;
  const channelReady = activeRuntimeTarget !== null || connected;

  // 5. Files, Directory Browser & .ipynb Sync Card (#6)
  const filesCard = el('section', 'card');
  const filesHeader = el('div', 'section-header');
  filesHeader.appendChild(el('h2', 'section-title', '文件传输、云端目录与 .ipynb 同步'));
  const allowedDirsLabel = (state?.allowed_dirs && state.allowed_dirs.length > 0)
    ? state.allowed_dirs.join('; ')
    : '未配置 COLAB_MCP_ALLOWED_DIRS';
  filesHeader.appendChild(el('span', 'muted', `本地白名单: ${allowedDirsLabel}`));
  filesCard.appendChild(filesHeader);

  const channelRow = el('div', 'input-row');
  channelRow.style.marginTop = '0';
  const chSelect = el('select', 'select-input select-full');
  chSelect.disabled = isBusy;
  const brOpt = el(
    'option',
    undefined,
    `浏览器会话 (${state?.active_session_id ?? 'default'} · ${connected ? '200 已连接' : '503 未连接'} · 上限 20MB)`,
  );
  brOpt.value = 'browser';
  if (targetChannel === 'browser') brOpt.selected = true;
  chSelect.appendChild(brOpt);
  for (const rt of cloudRuntimes) {
    const rtOpt = el(
      'option',
      undefined,
      `无头云端直传 HTTP (${rt.runtimeSpec?.accelerator ?? 'RUNTIME'} · ${rt.name.split('/').pop()} · 免浏览器/100MB)`,
    );
    rtOpt.value = rt.name;
    if (targetChannel === rt.name) rtOpt.selected = true;
    chSelect.appendChild(rtOpt);
  }
  chSelect.addEventListener('change', () => {
    targetChannel = chSelect.value;
    render();
  });
  channelRow.appendChild(chSelect);
  filesCard.appendChild(channelRow);

  const tabBar = el('div', 'tab-bar');
  for (const [tabKey, tabTitle] of [
    ['transfer', '上传 / 下载'],
    ['browse', '云端目录 (/content)'],
    ['ipynb', '.ipynb 同步'],
  ] as const) {
    const tBtn = el('button', filesTab === tabKey ? 'tab-btn active' : 'tab-btn', tabTitle);
    tBtn.type = 'button';
    tBtn.disabled = isBusy;
    tBtn.addEventListener('click', () => {
      filesTab = tabKey;
      render();
    });
    tabBar.appendChild(tBtn);
  }
  filesCard.appendChild(tabBar);

  if (filesTab === 'transfer') {
    const r1 = el('div', 'input-row');
    const localIn = el('input', 'text-input');
    localIn.type = 'text';
    localIn.value = transferLocalPath;
    localIn.placeholder = '本地文件路径（须在白名单目录内）';
    localIn.disabled = isBusy;
    localIn.addEventListener('input', () => {
      transferLocalPath = localIn.value;
    });
    r1.appendChild(localIn);

    const remoteIn = el('input', 'text-input');
    remoteIn.type = 'text';
    remoteIn.value = transferRemotePath;
    remoteIn.placeholder = '云端 /content/... 路径（上传留空用原文件名）';
    remoteIn.disabled = isBusy;
    remoteIn.addEventListener('input', () => {
      transferRemotePath = remoteIn.value;
    });
    r1.appendChild(remoteIn);
    filesCard.appendChild(r1);

    const cbRow = el('div', 'checkbox-row');
    const ovLabel = el('label', 'checkbox-label');
    const ovCb = document.createElement('input');
    ovCb.type = 'checkbox';
    ovCb.checked = transferOverwrite;
    ovCb.disabled = isBusy;
    ovCb.addEventListener('change', () => {
      transferOverwrite = ovCb.checked;
    });
    ovLabel.appendChild(ovCb);
    ovLabel.appendChild(document.createTextNode('允许覆盖同名文件'));
    cbRow.appendChild(ovLabel);
    filesCard.appendChild(cbRow);

    const tBtns = el('div', 'actions-row');
    const upBtn = el(
      'button',
      'btn btn-primary btn-sm',
      busyAction === 'file-upload' ? '上传中...' : '上传到 Colab',
    );
    upBtn.type = 'button';
    upBtn.disabled = isBusy || !channelReady;
    upBtn.addEventListener('click', () => {
      void handleUploadFile(activeRuntimeTarget);
    });
    tBtns.appendChild(upBtn);

    const dlBtn = el(
      'button',
      'btn btn-sm',
      busyAction === 'file-download' ? '下载中...' : '从 Colab 下载',
    );
    dlBtn.type = 'button';
    dlBtn.disabled = isBusy || !channelReady;
    dlBtn.addEventListener('click', () => {
      void handleDownloadFile(activeRuntimeTarget);
    });
    tBtns.appendChild(dlBtn);
    filesCard.appendChild(tBtns);
  } else if (filesTab === 'browse') {
    const bRow = el('div', 'input-row');
    const dirIn = el('input', 'text-input');
    dirIn.type = 'text';
    dirIn.value = browseDirPath;
    dirIn.placeholder = '/content';
    dirIn.disabled = isBusy;
    dirIn.addEventListener('input', () => {
      browseDirPath = dirIn.value;
    });
    bRow.appendChild(dirIn);

    const upDirBtn = el('button', 'btn btn-sm', '上一级');
    upDirBtn.type = 'button';
    upDirBtn.disabled = isBusy || !channelReady || browseDirPath.trim() === '/content';
    upDirBtn.addEventListener('click', () => {
      const parts = browseDirPath.replace(/\/+$/, '').split('/').filter(Boolean);
      if (parts.length > 1) {
        parts.pop();
        browseDirPath = '/' + parts.join('/');
      } else {
        browseDirPath = '/content';
      }
      void handleListRemoteFiles(activeRuntimeTarget);
    });
    bRow.appendChild(upDirBtn);

    const listDirBtn = el(
      'button',
      'btn btn-primary btn-sm',
      busyAction === 'file-list' ? '读取中...' : '刷新目录',
    );
    listDirBtn.type = 'button';
    listDirBtn.disabled = isBusy || !channelReady;
    listDirBtn.addEventListener('click', () => {
      void handleListRemoteFiles(activeRuntimeTarget);
    });
    bRow.appendChild(listDirBtn);
    filesCard.appendChild(bRow);

    if (!channelReady) {
      const empty = el('div', 'empty-state', '请先连接浏览器会话或切换目标通道到已创建的云端 Runtime。');
      empty.style.marginTop = '8px';
      filesCard.appendChild(empty);
    } else if (remoteFilesList.length === 0) {
      const empty = el('div', 'empty-state', '点击「刷新目录」查看 /content 下文件列表。');
      empty.style.marginTop = '8px';
      filesCard.appendChild(empty);
    } else {
      const fList = el('div', 'items-list');
      fList.style.marginTop = '8px';
      for (const entry of remoteFilesList) {
        const row = el('div', 'file-row');
        const main = el('div', 'file-row-main');
        main.appendChild(el('span', 'pill-tag', entry.type === 'directory' ? 'DIR' : 'FILE'));
        main.appendChild(el('span', 'file-row-name', entry.name));
        if (entry.size != null) {
          main.appendChild(el('span', 'muted', formatBytes(entry.size)));
        }
        row.appendChild(main);

        const rowBtn = el('button', 'btn btn-sm', entry.type === 'directory' ? '进入' : '选中下载');
        rowBtn.type = 'button';
        rowBtn.disabled = isBusy;
        rowBtn.addEventListener('click', () => {
          if (entry.type === 'directory') {
            browseDirPath = entry.path;
            void handleListRemoteFiles(activeRuntimeTarget);
          } else {
            transferRemotePath = entry.path;
            filesTab = 'transfer';
            render();
          }
        });
        row.appendChild(rowBtn);
        fList.appendChild(row);
      }
      filesCard.appendChild(fList);
    }
  } else {
    const nbRow = el('div', 'input-row');
    const nbIn = el('input', 'text-input');
    nbIn.type = 'text';
    nbIn.value = ipynbLocalPath;
    nbIn.placeholder = '本地 .ipynb 路径（须在白名单目录内）';
    nbIn.disabled = isBusy;
    nbIn.addEventListener('input', () => {
      ipynbLocalPath = nbIn.value;
    });
    nbRow.appendChild(nbIn);
    filesCard.appendChild(nbRow);

    const nbOpts = el('div', 'checkbox-row');
    const outLabel = el('label', 'checkbox-label');
    const outCb = document.createElement('input');
    outCb.type = 'checkbox';
    outCb.checked = ipynbIncludeOutputs;
    outCb.disabled = isBusy;
    outCb.addEventListener('change', () => {
      ipynbIncludeOutputs = outCb.checked;
    });
    outLabel.appendChild(outCb);
    outLabel.appendChild(document.createTextNode('导出包含单元格输出'));
    nbOpts.appendChild(outLabel);

    const repLabel = el('label', 'checkbox-label');
    const repCb = document.createElement('input');
    repCb.type = 'checkbox';
    repCb.checked = ipynbReplaceExisting;
    repCb.disabled = isBusy;
    repCb.addEventListener('change', () => {
      ipynbReplaceExisting = repCb.checked;
    });
    repLabel.appendChild(repCb);
    repLabel.appendChild(document.createTextNode('导入时替换现有单元格'));
    nbOpts.appendChild(repLabel);
    filesCard.appendChild(nbOpts);

    const nbBtns = el('div', 'actions-row');
    const syncBtn = el(
      'button',
      'btn btn-primary btn-sm',
      busyAction === 'nb-sync' ? '导出中...' : '导出云端 → 本地 .ipynb',
    );
    syncBtn.type = 'button';
    syncBtn.disabled = isBusy || !connected;
    syncBtn.addEventListener('click', () => {
      void handleSyncNotebookToLocal();
    });
    nbBtns.appendChild(syncBtn);

    const loadNbBtn = el(
      'button',
      'btn btn-sm',
      busyAction === 'nb-load' ? '导入中...' : '导入本地 .ipynb → 云端',
    );
    loadNbBtn.type = 'button';
    loadNbBtn.disabled = isBusy || !connected;
    loadNbBtn.addEventListener('click', () => {
      void handleLoadLocalNotebook();
    });
    nbBtns.appendChild(loadNbBtn);
    filesCard.appendChild(nbBtns);
    if (!connected) {
      const nbHint = el('div', 'spec-detail-note', '提示：.ipynb 单元格同步需先连接一个浏览器 Notebook 会话。');
      nbHint.style.marginTop = '6px';
      filesCard.appendChild(nbHint);
    }
  }
  root.appendChild(filesCard);

  // 6. Background Jobs Card
  const jobsCard = el('section', 'card');
  const jobsHeader = el('div', 'section-header');
  jobsHeader.appendChild(
    el(
      'h2',
      'section-title',
      `后台任务 (${jobsList.length})${activeRuntimeTarget ? ` · 云端 ${activeRuntimeTarget.split('/').pop()}` : ''}`,
    ),
  );
  const refreshJobsBtn = el(
    'button',
    'btn btn-sm',
    busyAction === 'jobs-list' ? '刷新中...' : '刷新任务',
  );
  refreshJobsBtn.type = 'button';
  refreshJobsBtn.disabled = isBusy || !channelReady;
  refreshJobsBtn.addEventListener('click', () => {
    void handleListJobs(activeRuntimeTarget);
  });
  jobsHeader.appendChild(refreshJobsBtn);
  jobsCard.appendChild(jobsHeader);

  const jobLaunchRow = el('div', 'input-row');
  jobLaunchRow.style.marginTop = '0';
  const jNameIn = el('input', 'text-input');
  jNameIn.type = 'text';
  jNameIn.value = jobNameInput;
  jNameIn.placeholder = '任务名（如 train-1）';
  jNameIn.disabled = isBusy;
  jNameIn.addEventListener('input', () => {
    jobNameInput = jNameIn.value;
  });
  jobLaunchRow.appendChild(jNameIn);

  const jCwdIn = el('input', 'text-input');
  jCwdIn.type = 'text';
  jCwdIn.value = jobCwdInput;
  jCwdIn.placeholder = '工作目录（默认 /content）';
  jCwdIn.disabled = isBusy;
  jCwdIn.addEventListener('input', () => {
    jobCwdInput = jCwdIn.value;
  });
  jobLaunchRow.appendChild(jCwdIn);
  jobsCard.appendChild(jobLaunchRow);

  const jobCmdRow = el('div', 'input-row');
  const jCmdIn = el('input', 'text-input');
  jCmdIn.type = 'text';
  jCmdIn.value = jobCommandInput;
  jCmdIn.placeholder = '后台 Shell 命令（如 python3 train.py --epochs 10）';
  jCmdIn.disabled = isBusy;
  jCmdIn.addEventListener('input', () => {
    jobCommandInput = jCmdIn.value;
  });
  jobCmdRow.appendChild(jCmdIn);

  const startJobBtn = el(
    'button',
    'btn btn-primary btn-sm',
    busyAction === 'jobs-start' ? '启动中...' : '启动后台任务',
  );
  startJobBtn.type = 'button';
  startJobBtn.disabled = isBusy || !channelReady;
  startJobBtn.addEventListener('click', () => {
    void handleStartJob(activeRuntimeTarget);
  });
  jobCmdRow.appendChild(startJobBtn);
  jobsCard.appendChild(jobCmdRow);

  if (!channelReady) {
    const empty = el('div', 'empty-state', '连接浏览器会话或选择云端 Runtime 通道后，可无阻塞启动并追踪后台任务。');
    empty.style.marginTop = '8px';
    jobsCard.appendChild(empty);
  } else if (jobsList.length === 0) {
    const empty = el('div', 'empty-state', '暂无后台任务（可在上方启动，或通过 /colab 启动长任务）。');
    empty.style.marginTop = '8px';
    jobsCard.appendChild(empty);
  } else {
    const jList = el('div', 'items-list');
    jList.style.marginTop = '8px';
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
        void handlePollJob(job.name, activeRuntimeTarget);
      });
      acts.appendChild(logBtn);

      if (job.status === 'running') {
        const stopBtn = el('button', 'btn btn-sm btn-danger', '停止');
        stopBtn.type = 'button';
        stopBtn.disabled = isBusy;
        stopBtn.addEventListener('click', () => {
          void handleStopJob(job.name, activeRuntimeTarget);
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
  const orderedSpecs = getNormalizedSpecs();
  const target = resolveActiveSpec(orderedSpecs);
  const label = formatSpecOptionLabel(target);
  busyAction = 'cloud-create';
  bannerState = { kind: 'info', text: `正在向 Colab 申请 ${label} Runtime...` };
  cloudAuthRemediation = null;
  render();
  try {
    const res = await app.callServerTool(
      {
        name: 'create_colab_runtime',
        arguments: {
          accelerator: target.accelerator,
          variant: target.variant,
          shape: target.shape,
        },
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
      bannerState = { kind: 'info', text: `已成功创建 ${label} Runtime。` };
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

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

async function handleSwitchBrowserSession(sessionId: string): Promise<void> {
  busyAction = `sess-switch:${sessionId}`;
  bannerState = null;
  render();
  try {
    const res = await app.callServerTool({
      name: 'switch_colab_browser_session',
      arguments: { session_id: sessionId },
    });
    const payload = res.structuredContent as ActionResponse | undefined;
    if (res.isError || payload?.ok === false) {
      bannerState = { kind: 'error', text: payload?.error || '切换会话失败' };
    } else {
      const stateRes = await app.callServerTool({
        name: 'colab_panel_get_state',
        arguments: {},
      });
      if (isStatusSnapshot(stateRes.structuredContent)) {
        currentState = stateRes.structuredContent;
        lastUpdated = nowTimeLabel();
      }
      bannerState = { kind: 'info', text: `已切换到浏览器会话 ${sessionId}。` };
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `切换异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleOpenNewBrowserSession(): Promise<void> {
  busyAction = 'sess-open';
  const trimmedUrl = notebookUrlInput.trim();
  bannerState = { kind: 'info', text: '正在创建新浏览器会话并等待 Colab 握手（最长 60 秒）...' };
  render();
  try {
    const args: Record<string, unknown> = {
      activate: true,
      open_browser: true,
    };
    if (trimmedUrl) args.notebook_url = trimmedUrl;
    const res = await app.callServerTool(
      { name: 'open_colab_browser_session', arguments: args },
      { timeout: 75000 },
    );
    const payload = res.structuredContent as ActionResponse | undefined;
    const stateRes = await app.callServerTool({
      name: 'colab_panel_get_state',
      arguments: {},
    });
    if (isStatusSnapshot(stateRes.structuredContent)) {
      currentState = stateRes.structuredContent;
      lastUpdated = nowTimeLabel();
    }
    if (res.isError || payload?.ok === false) {
      bannerState = {
        kind: 'error',
        text: payload?.error || extractTextContent(res) || '新建浏览器会话未完成连接',
      };
    } else {
      bannerState = {
        kind: 'info',
        text: `已连接并切换到新会话 ${payload?.session_id ?? ''}。`,
      };
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `新建会话异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleCloseBrowserSession(sessionId: string): Promise<void> {
  busyAction = `sess-close:${sessionId}`;
  bannerState = null;
  render();
  try {
    const res = await app.callServerTool({
      name: 'close_colab_browser_session',
      arguments: { session_id: sessionId },
    });
    const payload = res.structuredContent as ActionResponse | undefined;
    if (res.isError || payload?.ok === false) {
      bannerState = { kind: 'error', text: payload?.error || '关闭会话失败' };
    } else {
      const stateRes = await app.callServerTool({
        name: 'colab_panel_get_state',
        arguments: {},
      });
      if (isStatusSnapshot(stateRes.structuredContent)) {
        currentState = stateRes.structuredContent;
        lastUpdated = nowTimeLabel();
      }
      bannerState = { kind: 'info', text: `已关闭会话 ${sessionId}。` };
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `关闭会话异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleListHeadlessSessions(): Promise<void> {
  if (!selectedHeadlessRuntime) return;
  busyAction = 'headless-sess-list';
  bannerState = null;
  render();
  try {
    const res = await app.callServerTool({
      name: 'list_colab_sessions',
      arguments: { runtime_name: selectedHeadlessRuntime },
    });
    const payload = res.structuredContent as ActionResponse | undefined;
    if (res.isError || payload?.ok === false) {
      bannerState = { kind: 'error', text: payload?.error || '查询云端 Session 失败' };
    } else {
      const rawList = (payload?.data as { sessions?: CloudSessionEntry[] } | undefined)?.sessions;
      headlessSessions = Array.isArray(rawList) ? rawList : [];
      if (
        selectedHeadlessSession &&
        !headlessSessions.some((s) => s.name === selectedHeadlessSession)
      ) {
        selectedHeadlessSession = headlessSessions[0]?.name ?? '';
      }
      bannerState = { kind: 'info', text: `已获取 ${headlessSessions.length} 个云端内核 Session。` };
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `查询 Session 异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleCreateHeadlessSession(): Promise<void> {
  if (!selectedHeadlessRuntime) return;
  busyAction = 'headless-sess-create';
  bannerState = null;
  render();
  try {
    const res = await app.callServerTool({
      name: 'create_colab_session',
      arguments: { runtime_name: selectedHeadlessRuntime },
    });
    const payload = res.structuredContent as ActionResponse | undefined;
    if (res.isError || payload?.ok === false) {
      bannerState = { kind: 'error', text: payload?.error || '创建云端 Session 失败' };
    } else {
      const createdName = (payload?.data as { name?: string } | undefined)?.name;
      if (createdName) {
        if (!headlessSessions.some((s) => s.name === createdName)) {
          headlessSessions = [...headlessSessions, { name: createdName }];
        }
        selectedHeadlessSession = createdName;
      }
      bannerState = { kind: 'info', text: `已创建云端内核 Session。` };
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `创建 Session 异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleDeleteHeadlessSession(sessionName: string): Promise<void> {
  busyAction = 'headless-sess-del';
  bannerState = null;
  render();
  try {
    const res = await app.callServerTool({
      name: 'delete_colab_session',
      arguments: { session_name: sessionName },
    });
    const payload = res.structuredContent as ActionResponse | undefined;
    if (res.isError || payload?.ok === false) {
      bannerState = { kind: 'error', text: payload?.error || '关闭 Session 失败' };
    } else {
      headlessSessions = headlessSessions.filter((s) => s.name !== sessionName);
      if (selectedHeadlessSession === sessionName) {
        selectedHeadlessSession = headlessSessions[0]?.name ?? '';
      }
      bannerState = { kind: 'info', text: '已关闭云端内核 Session。' };
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `关闭 Session 异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleExecuteHeadlessCode(code: string): Promise<void> {
  if (!selectedHeadlessRuntime && !selectedHeadlessSession) return;
  if (!code.trim()) {
    bannerState = { kind: 'error', text: '请输入要执行的代码。' };
    render();
    return;
  }
  busyAction = 'headless-exec';
  bannerState = { kind: 'info', text: '正在云端 Jupyter 内核无头执行（无需浏览器）...' };
  render();
  try {
    const args: Record<string, unknown> = { code, timeout_seconds: 120 };
    if (selectedHeadlessSession) {
      args.session_name = selectedHeadlessSession;
    } else {
      args.runtime_name = selectedHeadlessRuntime;
    }
    const res = await app.callServerTool(
      { name: 'execute_colab_code', arguments: args },
      { timeout: 140000 },
    );
    const payload = res.structuredContent as ActionResponse | undefined;
    if (payload?.session) {
      selectedHeadlessSession = payload.session;
      if (!headlessSessions.some((s) => s.name === payload.session)) {
        headlessSessions = [...headlessSessions, { name: payload.session }];
      }
    }
    const outText = payload?.text || extractTextContent(res);
    headlessExecOutput = {
      ok: Boolean(payload?.ok ?? !res.isError),
      session: payload?.session ?? selectedHeadlessSession,
      text: outText || payload?.error || '(无输出)',
    };
    if (res.isError || payload?.ok === false) {
      bannerState = {
        kind: 'error',
        text: payload?.error || '无头执行返回错误',
      };
    } else {
      bannerState = { kind: 'info', text: '云端无头执行完成。' };
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `无头执行异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleUploadFile(runtimeName: string | null): Promise<void> {
  busyAction = 'file-upload';
  bannerState = { kind: 'info', text: '正在校验 SHA-256 并上传文件到 Colab...' };
  render();
  try {
    const args: Record<string, unknown> = {
      local_path: transferLocalPath.trim(),
      overwrite: transferOverwrite,
    };
    if (transferRemotePath.trim()) args.remote_path = transferRemotePath.trim();
    if (runtimeName) args.runtime_name = runtimeName;
    const res = await app.callServerTool(
      { name: 'upload_local_file', arguments: args },
      { timeout: 120000 },
    );
    const payload = res.structuredContent as ActionResponse | undefined;
    if (res.isError || payload?.ok === false) {
      bannerState = {
        kind: 'error',
        text: payload?.error || extractTextContent(res) || '上传失败',
      };
    } else {
      bannerState = {
        kind: 'info',
        text: `上传成功：${payload?.remote_path ?? ''} (${payload?.size ?? 0} bytes)`,
      };
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `上传异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleDownloadFile(runtimeName: string | null): Promise<void> {
  busyAction = 'file-download';
  bannerState = { kind: 'info', text: '正在从 Colab 下载文件并校验 SHA-256...' };
  render();
  try {
    const args: Record<string, unknown> = {
      remote_path: transferRemotePath.trim(),
      local_path: transferLocalPath.trim(),
      overwrite: transferOverwrite,
    };
    if (runtimeName) args.runtime_name = runtimeName;
    const res = await app.callServerTool(
      { name: 'download_colab_file', arguments: args },
      { timeout: 120000 },
    );
    const payload = res.structuredContent as ActionResponse | undefined;
    if (res.isError || payload?.ok === false) {
      bannerState = {
        kind: 'error',
        text: payload?.error || extractTextContent(res) || '下载失败',
      };
    } else {
      bannerState = {
        kind: 'info',
        text: `下载成功：${payload?.local_path ?? ''} (${payload?.size ?? 0} bytes)`,
      };
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `下载异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleListRemoteFiles(runtimeName: string | null): Promise<void> {
  busyAction = 'file-list';
  bannerState = null;
  render();
  try {
    const args: Record<string, unknown> = {
      remote_dir: browseDirPath.trim() || '/content',
    };
    if (runtimeName) args.runtime_name = runtimeName;
    const res = await app.callServerTool({ name: 'list_colab_files', arguments: args });
    const payload = res.structuredContent as ActionResponse | undefined;
    if (res.isError || payload?.ok === false) {
      bannerState = {
        kind: 'error',
        text: payload?.error || extractTextContent(res) || '读取云端目录失败',
      };
    } else {
      remoteFilesList = Array.isArray(payload?.files) ? payload.files : [];
      bannerState = {
        kind: 'info',
        text: `目录 ${browseDirPath.trim() || '/content'} 共 ${remoteFilesList.length} 项。`,
      };
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `读取目录异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleSyncNotebookToLocal(): Promise<void> {
  busyAction = 'nb-sync';
  bannerState = { kind: 'info', text: '正在导出当前 Notebook 为 .ipynb...' };
  render();
  try {
    const res = await app.callServerTool({
      name: 'sync_notebook_to_local',
      arguments: {
        local_path: ipynbLocalPath.trim(),
        include_outputs: ipynbIncludeOutputs,
      },
    });
    const payload = res.structuredContent as ActionResponse | undefined;
    if (res.isError || payload?.ok === false) {
      bannerState = { kind: 'error', text: payload?.error || '导出 .ipynb 失败' };
    } else {
      bannerState = {
        kind: 'info',
        text: `已导出 ${payload?.cell_count ?? 0} 个单元格至 ${payload?.local_path ?? ''}`,
      };
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `导出异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleLoadLocalNotebook(): Promise<void> {
  busyAction = 'nb-load';
  bannerState = { kind: 'info', text: '正在导入本地 .ipynb 到 Colab...' };
  render();
  try {
    const res = await app.callServerTool({
      name: 'load_local_notebook',
      arguments: {
        local_path: ipynbLocalPath.trim(),
        replace_existing: ipynbReplaceExisting,
      },
    });
    const payload = res.structuredContent as ActionResponse | undefined;
    if (res.isError || payload?.ok === false) {
      bannerState = { kind: 'error', text: payload?.error || '导入 .ipynb 失败' };
    } else {
      const stateRes = await app.callServerTool({
        name: 'colab_panel_get_state',
        arguments: {},
      });
      if (isStatusSnapshot(stateRes.structuredContent)) {
        currentState = stateRes.structuredContent;
        lastUpdated = nowTimeLabel();
      }
      bannerState = {
        kind: 'info',
        text: `已导入 ${payload?.inserted_cells ?? 0} 个单元格到当前 Colab。`,
      };
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `导入异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleStartJob(runtimeName: string | null): Promise<void> {
  if (!jobNameInput.trim() || !jobCommandInput.trim()) {
    bannerState = { kind: 'error', text: '请填写任务名与后台命令。' };
    render();
    return;
  }
  busyAction = 'jobs-start';
  bannerState = { kind: 'info', text: `正在启动后台任务 ${jobNameInput.trim()}...` };
  render();
  try {
    const args: Record<string, unknown> = {
      name: jobNameInput.trim(),
      command: jobCommandInput.trim(),
      cwd: jobCwdInput.trim() || '/content',
    };
    if (runtimeName) args.runtime_name = runtimeName;
    const res = await app.callServerTool({ name: 'start_colab_job', arguments: args });
    const payload = res.structuredContent as ActionResponse | undefined;
    if (res.isError || payload?.ok === false) {
      bannerState = { kind: 'error', text: payload?.error || '启动后台任务失败' };
    } else {
      bannerState = { kind: 'info', text: `后台任务 ${jobNameInput.trim()} 已启动。` };
      const listArgs: Record<string, unknown> = {};
      if (runtimeName) listArgs.runtime_name = runtimeName;
      const listRes = await app.callServerTool({ name: 'list_colab_jobs', arguments: listArgs });
      const listPayload = listRes.structuredContent as ActionResponse | undefined;
      if (Array.isArray(listPayload?.jobs)) jobsList = listPayload.jobs;
    }
  } catch (err) {
    bannerState = {
      kind: 'error',
      text: `启动任务异常: ${err instanceof Error ? err.message : String(err)}`,
    };
  } finally {
    busyAction = null;
    render();
  }
}

async function handleListJobs(runtimeName: string | null): Promise<void> {
  busyAction = 'jobs-list';
  bannerState = null;
  render();
  try {
    const args: Record<string, unknown> = {};
    if (runtimeName) args.runtime_name = runtimeName;
    const res = await app.callServerTool({ name: 'list_colab_jobs', arguments: args });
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

async function handlePollJob(name: string, runtimeName: string | null): Promise<void> {
  busyAction = `job-poll:${name}`;
  bannerState = null;
  render();
  try {
    const args: Record<string, unknown> = { name, tail_lines: 100 };
    if (runtimeName) args.runtime_name = runtimeName;
    const res = await app.callServerTool({
      name: 'poll_colab_job',
      arguments: args,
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

async function handleStopJob(name: string, runtimeName: string | null): Promise<void> {
  busyAction = `job-stop:${name}`;
  bannerState = { kind: 'info', text: `正在停止任务 ${name}...` };
  render();
  try {
    const args: Record<string, unknown> = { name, force: false };
    if (runtimeName) args.runtime_name = runtimeName;
    const res = await app.callServerTool({
      name: 'stop_colab_job',
      arguments: args,
    });
    const payload = res.structuredContent as ActionResponse | undefined;
    if (res.isError || payload?.ok === false) {
      bannerState = { kind: 'error', text: payload?.error || '停止任务失败' };
    } else {
      bannerState = { kind: 'info', text: `已向任务 ${name} 发送停止信号。` };
      const listArgs: Record<string, unknown> = {};
      if (runtimeName) listArgs.runtime_name = runtimeName;
      const listRes = await app.callServerTool({ name: 'list_colab_jobs', arguments: listArgs });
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
