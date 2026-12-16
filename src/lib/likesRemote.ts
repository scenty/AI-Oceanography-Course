/**
 * 点赞计数持久化：
 * - 主数据源：Abacus 免费计数器（abacus.jasoncameron.dev），国内可直连、支持 CORS。
 *   命名空间 ai-oceanography-course / key likes，当前值可由 /get 读取、/hit 原子 +1。
 * - 备源：VITE_LIKES_API_URL 指向的自建接口（EdgeOne / Vercel 等，国内访问不稳定时自动回退）；
 *   读取还会回退到 jsDelivr / GitHub raw 上的 public/likes.json，最后回退 localStorage。
 * - 本地 localStorage 仅作缓存与离线兜底。
 */

const LS_KEY = 'aio_likes';
const LS_LIKED_AT = 'aio_liked_at';

const COUNTER_BASE = 'https://abacus.jasoncameron.dev';
const COUNTER_GET_URL = `${COUNTER_BASE}/get/ai-oceanography-course/likes`;
const COUNTER_HIT_URL = `${COUNTER_BASE}/hit/ai-oceanography-course/likes`;
const FETCH_TIMEOUT_MS = 8000;

/** 备用 POST/GET 的完整 URL，例如 https://likes.aioceanography.top/api/like */
export function getLikesApiUrl(): string | null {
  const u = import.meta.env.VITE_LIKES_API_URL?.trim();
  return u || null;
}

/** GitHub 仓库中 public/likes.json 的 jsDelivr 加速地址（国内可访问） */
export function getLikesJsonCdnUrl(): string | null {
  const owner = import.meta.env.VITE_GH_OWNER?.trim();
  const repo = import.meta.env.VITE_GH_REPO?.trim();
  const branch = import.meta.env.VITE_GH_BRANCH?.trim() || 'main';
  if (!owner || !repo) return null;
  return `https://cdn.jsdelivr.net/gh/${owner}/${repo}@${branch}/public/likes.json`;
}

export function getLikesJsonRawUrl(): string | null {
  const owner = import.meta.env.VITE_GH_OWNER?.trim();
  const repo = import.meta.env.VITE_GH_REPO?.trim();
  const branch = import.meta.env.VITE_GH_BRANCH?.trim() || 'main';
  if (!owner || !repo) return null;
  return `https://raw.githubusercontent.com/${owner}/${repo}/${branch}/public/likes.json`;
}

function parseCount(value: unknown): number | null {
  const n = Number(value);
  if (!Number.isFinite(n)) return null;
  return Math.max(0, Math.floor(n));
}

function fetchWithTimeout(url: string, init?: RequestInit): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
  return fetch(url, { ...init, signal: controller.signal }).finally(() => clearTimeout(timer));
}

async function fetchCountFromUrl(url: string, init?: RequestInit): Promise<number | null> {
  return fetchWithTimeout(url, init)
    .then(async (res) => {
      if (!res.ok) return null;
      const data = (await res.json()) as { count?: unknown; value?: unknown };
      return parseCount(data.count ?? data.value);
    })
    .catch(() => null);
}

/** 读取远程点赞总数：Abacus → 自建 API → jsDelivr → GitHub raw → localStorage */
export async function fetchRemoteLikes(): Promise<number> {
  const fromCounter = await fetchCountFromUrl(`${COUNTER_GET_URL}?t=${Date.now()}`);
  if (fromCounter !== null) {
    writeLikesLocalStorage(fromCounter);
    return fromCounter;
  }

  const apiUrl = getLikesApiUrl();
  if (apiUrl) {
    const fromApi = await fetchCountFromUrl(apiUrl, { method: 'GET' });
    if (fromApi !== null) {
      writeLikesLocalStorage(fromApi);
      return fromApi;
    }
  }

  const cdnUrl = getLikesJsonCdnUrl();
  if (cdnUrl) {
    const fromCdn = await fetchCountFromUrl(`${cdnUrl}?t=${Date.now()}`);
    if (fromCdn !== null) {
      writeLikesLocalStorage(fromCdn);
      return fromCdn;
    }
  }

  const rawUrl = getLikesJsonRawUrl();
  if (rawUrl) {
    const fromRaw = await fetchCountFromUrl(`${rawUrl}?t=${Date.now()}`);
    if (fromRaw !== null) {
      writeLikesLocalStorage(fromRaw);
      return fromRaw;
    }
  }

  return readLikesLocalStorage();
}

/**
 * 远程点赞 +1。
 * - 优先 Abacus /hit 原子自增并返回最新总数
 * - 失败时尝试自建 API 的 POST
 * - 全部失败返回 null（调用方回滚乐观更新并允许重试）
 */
export async function incrementRemoteLikes(): Promise<number | null> {
  const fromCounter = await fetchCountFromUrl(`${COUNTER_HIT_URL}?t=${Date.now()}`);
  if (fromCounter !== null) {
    writeLikesLocalStorage(fromCounter);
    return fromCounter;
  }

  const apiUrl = getLikesApiUrl();
  if (!apiUrl) return null;

  return fetchWithTimeout(apiUrl, { method: 'POST' })
    .then(async (res) => {
      if (!res.ok) return null;
      const data = (await res.json()) as { count?: unknown; value?: unknown };
      const count = parseCount(data.count ?? data.value);
      if (count === null) return null;
      writeLikesLocalStorage(count);
      return count;
    })
    .catch(() => null);
}

export function readLikesLocalStorage(): number {
  const raw = window.localStorage.getItem(LS_KEY);
  const n = raw ? Number(raw) : 0;
  return Number.isFinite(n) ? Math.max(0, Math.floor(n)) : 0;
}

export function writeLikesLocalStorage(n: number) {
  window.localStorage.setItem(LS_KEY, String(Math.max(0, Math.floor(n))));
}

/** 检查用户最近 24 小时内是否已经点过赞（前端防重复） */
export function hasLikedRecently(): boolean {
  const raw = window.localStorage.getItem(LS_LIKED_AT);
  if (!raw) return false;
  const likedAt = Number(raw);
  if (!Number.isFinite(likedAt)) return false;
  return Date.now() - likedAt < 24 * 60 * 60 * 1000;
}

export function markLiked() {
  window.localStorage.setItem(LS_LIKED_AT, String(Date.now()));
}

export function clearLiked() {
  window.localStorage.removeItem(LS_LIKED_AT);
}
