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
  gpu_output?: string;
  cell_id?: string;
  run_result?: { cell_id: string; output: string };
  state?: StatusSnapshot;
}

let currentState: StatusSnapshot | null = null;
let gpuResult: { cell_id?: string; output: string } | null = null;
let bannerState: { kind: 'info' | 'error'; text: string } | null = null;
let busyAction: string | null = null;
let lastUpdated = '';
let canSendMessage = false;
let hasReceivedInitialResult = false;

const root = document.getElementById('root')!;

const app = new App({ name: 'Google Colab Panel', version: '1.0.0' }, {});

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
  const d = new Date();
  return d.toLocaleTimeString('zh-CN', { hour12: false });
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

function render(): void {
  root.replaceChildren();

  const state = currentState;
  const isBusy = busyAction !== null;
  const connected = Boolean(state?.connected);

  // 1. Header & Status Card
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
  const badgeText = state
    ? `${state.status_code} ${state.status}`
    : '初始化中...';
  titleWrap.appendChild(el('span', badgeClass, badgeText));
  headerRow.appendChild(titleWrap);

  if (lastUpdated) {
    headerRow.appendChild(el('span', 'muted', `更新于 ${lastUpdated}`));
  }
  headerCard.appendChild(headerRow);

  // Metadata grid
  const metaGrid = el('div', 'meta-grid');
  const wsEndpoint =
    state?.ws_port != null
      ? `ws://${state.ws_host ?? 'localhost'}:${state.ws_port}`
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

  // Action buttons
  const actionsRow = el('div', 'actions-row');

  const connectBtn = el(
    'button',
    'btn btn-primary',
    busyAction === 'connect'
      ? '正在等待浏览器连接...'
      : connected
        ? '重新唤醒 / 检查浏览器'
        : '连接 / 打开 Colab',
  );
  connectBtn.type = 'button';
  connectBtn.disabled = isBusy;
  connectBtn.addEventListener('click', () => {
    void handleConnect();
  });
  actionsRow.appendChild(connectBtn);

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

  if (state?.unlocked_tools && state.unlocked_tools.length > 0) {
    const chips = el('div', 'tools-chips');
    for (const toolName of state.unlocked_tools) {
      chips.appendChild(el('span', 'tool-chip', toolName));
    }
    headerCard.appendChild(chips);
  }

  root.appendChild(headerCard);

  // 2. Banner (warnings / status / errors)
  const activeBanner = bannerState
    ?? (state?.warning ? { kind: 'error' as const, text: state.warning } : null);
  if (activeBanner) {
    root.appendChild(el('div', `banner ${activeBanner.kind}`, activeBanner.text));
  }

  // 3. GPU Check Output Card
  if (gpuResult) {
    const gpuCard = el('section', 'card');
    const gpuHeader = el('div', 'section-header');
    const gpuTitle = el(
      'h2',
      'section-title',
      gpuResult.cell_id ? `GPU 检测结果 (Cell: ${gpuResult.cell_id})` : 'GPU 检测结果',
    );
    gpuHeader.appendChild(gpuTitle);
    if (canSendMessage) {
      const sendGpuBtn = el('button', 'btn btn-sm', '发给对话');
      sendGpuBtn.type = 'button';
      sendGpuBtn.disabled = isBusy;
      sendGpuBtn.addEventListener('click', () => {
        void sendPromptToChat(
          `请查看刚才在 Colab 运行 nvidia-smi 的输出（Cell ID: ${gpuResult?.cell_id ?? '未知'}）：\n\`\`\`\n${gpuResult?.output ?? ''}\n\`\`\``,
        );
      });
      gpuHeader.appendChild(sendGpuBtn);
    }
    gpuCard.appendChild(gpuHeader);
    gpuCard.appendChild(
      el('pre', 'gpu-pre', gpuResult.output || '(无输出)'),
    );
    root.appendChild(gpuCard);
  }

  // 4. Cells List Card
  const cellsCard = el('section', 'card');
  const cellsHeader = el('div', 'section-header');
  const cells = state?.cells ?? [];
  cellsHeader.appendChild(
    el('h2', 'section-title', `Notebook 单元格 (${cells.length})`),
  );
  if (!connected) {
    cellsHeader.appendChild(
      el('span', 'muted', '连接 Colab 后可查看和运行单元格'),
    );
  }
  cellsCard.appendChild(cellsHeader);

  if (!connected) {
    cellsCard.appendChild(
      el(
        'div',
        'empty-state',
        '尚未连接到 Google Colab 浏览器会话。点击上方「连接 / 打开 Colab」即可唤起浏览器完成握手。',
      ),
    );
  } else if (cells.length === 0) {
    cellsCard.appendChild(
      el('div', 'empty-state', '当前 Notebook 暂无单元格。'),
    );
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

      card.appendChild(
        el('pre', 'code-pre', cell.source ? cell.source : '(空单元格)'),
      );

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
      bannerState = {
        kind: 'error',
        text: extractTextContent(res) || '刷新状态失败',
      };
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
  bannerState = {
    kind: 'info',
    text: '正在打开 Google Colab 并等待浏览器握手（最长等待 60 秒）...',
  };
  render();
  try {
    const res = await app.callServerTool(
      { name: 'open_colab_browser_connection', arguments: {} },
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

    if (succeeded || currentState?.connected) {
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
