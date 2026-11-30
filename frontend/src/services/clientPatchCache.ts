/**
 * 3G-Optimised Two-Tier Client Cache (In-Memory LRU Map + Browser IndexedDB).
 *
 * Ensures that once a sky patch's raw binary frames, manifest, and catalog overlays
 * are downloaded, all user-configurable options (combining epochs, wavelength filtering,
 * checking/unchecking known objects, pan/zoom, and click-to-track) execute locally
 * without refetching.
 *
 * Tier 1 — Insertion-ordered in-memory `Map`s acting as O(1) LRU caches so hot
 *          UI interactions resolve synchronously in well under 5 ms.
 * Tier 2 — IndexedDB database `star_hunters_patch_cache_v1` with the `sky_patches`
 *          and `catalogs` object stores so typed-array buffers survive page reloads.
 *
 * In headless/Node test environments `indexedDB` is absent, so every operation
 * gracefully degrades to the in-memory tier instead of throwing.
 */

import type {
  BinaryDtype,
  CatalogsResponse,
  SkyPatchManifest,
  SpectrumPayload,
} from '../types/contracts.ts';

/** Cached multi-epoch binary bundle and metadata persisted per sky patch. */
export interface CachedSkyPatchBundle {
  cacheKey: string;
  dtype?: BinaryDtype;
  manifest: SkyPatchManifest;
  epochBuffers: Float32Array[][];
  flagsBuffers: Uint8Array[];
  spectrum?: SpectrumPayload | null;
  storedAt: number;
  lastAccessed: number;
  expiresAt?: number;
}

/** A loaded sky patch bundle before it receives cache bookkeeping fields. */
export type SkyPatchBundleInput = Omit<
  CachedSkyPatchBundle,
  'cacheKey' | 'storedAt' | 'lastAccessed'
> &
  Partial<Pick<CachedSkyPatchBundle, 'storedAt' | 'lastAccessed' | 'expiresAt'>>;

/** Diagnostic statistics snapshot returned by {@link ClientPatchCache.getStats}. */
export interface ClientPatchCacheStats {
  memoryPatches: number;
  memoryCatalogs: number;
  maxEntries: number;
  indexedDbAvailable: boolean;
  patchHits: number;
  patchMisses: number;
  catalogHits: number;
  catalogMisses: number;
}

/** Timestamped entry constraint required by {@link TieredLruStore}. */
export interface LruTimestampedEntry {
  storedAt: number;
  lastAccessed: number;
  expiresAt?: number;
}

interface CatalogCacheEntry extends LruTimestampedEntry {
  value: CatalogsResponse;
}

/**
 * Canonical `preset:{slug}` cache key used by the preset tour.
 *
 * @param slug - Preset target identifier.
 * @returns Canonical preset cache key.
 */
export function presetCacheKey(slug: string): string {
  return `preset:${slug.trim()}`;
}

/**
 * Canonical cache key for a live `ra/dec/fov` query. The backend `grid_key`
 * (see `computeGridKey`) is already stable and URL-safe, so it is used verbatim.
 *
 * @param gridKey - Quantized backend grid key.
 * @returns Normalized cache key.
 */
export function gridCacheKey(gridKey: string): string {
  return gridKey.trim();
}

/**
 * Precision-qualified cache key so `float32` and `float16` bundles for the same
 * sky patch are stored as distinct entries in RAM and IndexedDB.
 */
export function livePatchCacheKey(gridKey: string, dtype: BinaryDtype): string {
  return `${gridKey.trim()}:${dtype}`;
}

/** Default 7-day client cache TTL matching backend IRSA weekly releases. */
export const DEFAULT_CLIENT_PATCH_TTL_MS = 7 * 24 * 3600 * 1000;
/** Minimum interval (5 minutes) between persisted `lastAccessed` metadata writes per key. */
export const DEFAULT_LAST_ACCESS_UPDATE_INTERVAL_MS = 5 * 60 * 1000;

/**
 * Parse passive backend TTL expiry from `X-Patch-TTL-Seconds` (or `Cache-Control: max-age`)
 * into a client-side `expiresAt` epoch-ms timestamp without extra network calls.
 *
 * @param headers - Fetch `Headers` (or header-like reader) from a `/sky-patch` or `/catalogs` response.
 * @param nowMs - Current wall-clock timestamp in milliseconds.
 * @returns Absolute `expiresAt` timestamp in milliseconds, or `undefined` when absent.
 */
export function parseBackendExpiryTimestamp(
  headers: Pick<Headers, 'get'> | null | undefined,
  nowMs: number = Date.now(),
): number | undefined {
  if (!headers || typeof headers.get !== 'function') {
    return undefined;
  }
  const rawPatchTtl = headers.get('X-Patch-TTL-Seconds');
  if (rawPatchTtl !== null && rawPatchTtl.trim() !== '') {
    const secs = Number(rawPatchTtl.trim());
    if (Number.isFinite(secs) && secs >= 0) {
      return nowMs + Math.round(secs * 1000);
    }
  }
  return undefined;
}

/** IndexedDB database name for persisted sky patch and catalog caches. */
export const PATCH_CACHE_DB_NAME = 'star_hunters_patch_cache_v1';
/** IndexedDB schema version (v2 adds lightweight `access_metadata` store). */
export const PATCH_CACHE_DB_VERSION = 2;
/** IndexedDB object store name for decoded sky patch bundles. */
export const PATCH_CACHE_STORE_PATCHES = 'sky_patches';
/** IndexedDB object store name for Stage A catalog overlay responses. */
export const PATCH_CACHE_STORE_CATALOGS = 'catalogs';
/** IndexedDB lightweight metadata store persisting `{ lastAccessed }` without rewriting binary blobs. */
export const PATCH_CACHE_STORE_METADATA = 'access_metadata';
/** Default per-store LRU capacity in entries. */
export const DEFAULT_MAX_MEMORY_PATCHES = 16;

/**
 * Generic two-tier LRU store backed by an in-memory `Map` (Tier 1) and an
 * IndexedDB object store (Tier 2).
 */
export class TieredLruStore<T extends LruTimestampedEntry> {
  private memory = new Map<string, T>();
  /** Session-local LRU stamps, used to prune IndexedDB even before access writes flush. */
  private accessOrder = new Map<string, number>();
  /** Last wall-clock time (ms) a key's `lastAccessed` stamp was flushed to `access_metadata`. */
  private lastPersistedTouchMs = new Map<string, number>();
  private hits = 0;
  private misses = 0;
  private readonly storeName: string;
  private readonly maxEntries: number;
  private readonly ttlMs: number | null;
  private readonly lastAccessUpdateIntervalMs: number;
  private readonly nextAccessStamp: () => number;
  private readonly openDb: () => Promise<IDBDatabase | null>;

  /**
   * Create a two-tier LRU store bound to an IndexedDB object store.
   *
   * @param options - Store name, capacity, monotonic stamp generator, and DB opener.
   */
  constructor(options: {
    storeName: string;
    maxEntries: number;
    ttlMs?: number | null;
    lastAccessUpdateIntervalMs?: number;
    nextAccessStamp: () => number;
    openDb: () => Promise<IDBDatabase | null>;
  }) {
    this.storeName = options.storeName;
    this.maxEntries = options.maxEntries;
    this.ttlMs = options.ttlMs ?? null;
    this.lastAccessUpdateIntervalMs = Math.max(
      0,
      options.lastAccessUpdateIntervalMs ?? DEFAULT_LAST_ACCESS_UPDATE_INTERVAL_MS,
    );
    this.nextAccessStamp = options.nextAccessStamp;
    this.openDb = options.openDb;
  }

  /** Number of entries currently resident in the Tier 1 in-memory `Map`. */
  public get memorySize(): number {
    return this.memory.size;
  }

  /** Cumulative cache hit count across Tier 1 and Tier 2 lookups. */
  public get hitCount(): number {
    return this.hits;
  }

  /** Cumulative cache miss count across Tier 1 and Tier 2 lookups. */
  public get missCount(): number {
    return this.misses;
  }

  /**
   * Retrieve an entry from Tier 1 memory or fall back to Tier 2 IndexedDB.
   *
   * @param key - Canonical store key.
   * @returns Cached entry if present, otherwise `null`.
   */
  private isExpired(entry: T): boolean {
    const now = Date.now();
    if (typeof entry.expiresAt === 'number' && Number.isFinite(entry.expiresAt)) {
      return now > entry.expiresAt;
    }
    if (
      this.ttlMs === null ||
      this.ttlMs <= 0 ||
      !entry.storedAt ||
      entry.storedAt < 1_000_000_000_000
    ) {
      return false;
    }
    return now - entry.storedAt > this.ttlMs;
  }

  private metaKey(key: string): string {
    return `${this.storeName}:${key}`;
  }

  public async get(key: string): Promise<T | null> {
    const inMem = this.memory.get(key);
    if (inMem) {
      if (this.isExpired(inMem)) {
        await this.delete(key);
        this.misses += 1;
        return null;
      }
      this.hits += 1;
      const stamp = this.touchMemory(key, inMem);
      this.maybePersistAccessMetadata(key, stamp);
      return inMem;
    }

    const fromIdb = await this.readFromIndexedDb(key);
    if (fromIdb) {
      if (this.isExpired(fromIdb)) {
        await this.delete(key);
        this.misses += 1;
        return null;
      }
      this.hits += 1;
      const stamp = this.nextAccessStamp();
      fromIdb.lastAccessed = stamp;
      this.accessOrder.set(key, stamp);
      this.putMemory(key, fromIdb);
      this.maybePersistAccessMetadata(key, stamp);
      return fromIdb;
    }

    this.misses += 1;
    return null;
  }

  /**
   * Synchronously retrieve an entry from Tier 1 memory without touching IndexedDB.
   *
   * @param key - Canonical store key.
   * @returns Cached entry in memory, or `null` on a Tier 1 miss.
   */
  public getSync(key: string): T | null {
    const inMem = this.memory.get(key);
    if (!inMem) {
      this.misses += 1;
      return null;
    }
    if (this.isExpired(inMem)) {
      void this.delete(key);
      this.misses += 1;
      return null;
    }
    this.hits += 1;
    const stamp = this.touchMemory(key, inMem);
    this.maybePersistAccessMetadata(key, stamp);
    return inMem;
  }

  /**
   * Check whether an entry exists in either Tier 1 memory or Tier 2 IndexedDB.
   *
   * @param key - Canonical store key.
   * @returns `true` if present in either tier.
   */
  public async has(key: string): Promise<boolean> {
    const inMem = this.memory.get(key);
    if (inMem) {
      if (this.isExpired(inMem)) {
        await this.delete(key);
        return false;
      }
      return true;
    }
    const fromIdb = await this.readFromIndexedDb(key);
    if (!fromIdb) return false;
    if (this.isExpired(fromIdb)) {
      await this.delete(key);
      return false;
    }
    return true;
  }

  /**
   * Store an entry in both Tier 1 memory and Tier 2 IndexedDB, enforcing LRU bounds.
   *
   * @param key - Canonical store key.
   * @param value - Entry to persist.
   */
  public async put(key: string, value: T): Promise<void> {
    const stamp = this.nextAccessStamp();
    const now = Date.now();
    const entry: T = {
      ...value,
      storedAt: value.storedAt || now,
      lastAccessed: stamp,
    };
    this.accessOrder.set(key, stamp);
    this.lastPersistedTouchMs.set(key, now);
    this.putMemory(key, entry);
    await this.writeToIndexedDb(key, entry, stamp);
    await this.pruneIndexedDb();
  }

  /**
   * Remove an entry from both Tier 1 memory and Tier 2 IndexedDB.
   *
   * @param key - Canonical store key.
   */
  public async delete(key: string): Promise<void> {
    this.memory.delete(key);
    this.accessOrder.delete(key);
    this.lastPersistedTouchMs.delete(key);
    await this.deleteFromIndexedDb(key);
  }

  /** Evict all Tier 1 in-memory entries while leaving Tier 2 IndexedDB intact. */
  public clearMemory(): void {
    this.memory.clear();
    this.accessOrder.clear();
    this.lastPersistedTouchMs.clear();
  }

  private touchMemory(key: string, entry: T): number {
    const stamp = this.nextAccessStamp();
    entry.lastAccessed = stamp;
    // JS Map.set() updates values in place without moving existing keys to the end of
    // iteration order; delete + set promotes `key` to most-recently-used in O(1).
    this.memory.delete(key);
    this.memory.set(key, entry);
    this.accessOrder.set(key, stamp);
    return stamp;
  }

  /**
   * Throttled fire-and-forget update to the tiny `access_metadata` IndexedDB store.
   * Avoids re-cloning multi-megabyte `Float32Array` bundles while preserving LRU order
   * across page reloads.
   */
  private maybePersistAccessMetadata(key: string, stamp: number): void {
    const now = Date.now();
    const prev = this.lastPersistedTouchMs.get(key);
    if (prev !== undefined && now - prev < this.lastAccessUpdateIntervalMs) {
      return;
    }
    this.lastPersistedTouchMs.set(key, now);
    void this.writeAccessMetadataOnly(key, stamp);
  }

  private async writeAccessMetadataOnly(key: string, stamp: number): Promise<void> {
    const db = await this.openDb();
    if (!db || !db.objectStoreNames.contains(PATCH_CACHE_STORE_METADATA)) return;
    await new Promise<void>((resolve) => {
      try {
        const tx = db.transaction(PATCH_CACHE_STORE_METADATA, 'readwrite');
        tx.objectStore(PATCH_CACHE_STORE_METADATA).put({ lastAccessed: stamp }, this.metaKey(key));
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
        tx.onabort = () => resolve();
      } catch {
        resolve();
      }
    });
  }

  private putMemory(key: string, entry: T): void {
    this.memory.delete(key);
    this.memory.set(key, entry);
    while (this.memory.size > this.maxEntries) {
      const oldestKey = this.memory.keys().next().value;
      if (oldestKey === undefined) break;
      this.memory.delete(oldestKey);
      this.accessOrder.delete(oldestKey);
      this.lastPersistedTouchMs.delete(oldestKey);
    }
  }

  private async readFromIndexedDb(key: string): Promise<T | null> {
    const db = await this.openDb();
    if (!db) return null;
    const hasMeta = db.objectStoreNames.contains(PATCH_CACHE_STORE_METADATA);
    return new Promise((resolve) => {
      try {
        const storeNames = hasMeta ? [this.storeName, PATCH_CACHE_STORE_METADATA] : this.storeName;
        const tx = db.transaction(storeNames, 'readonly');
        const store = tx.objectStore(this.storeName);
        const req = store.get(key);
        let entry: T | null = null;
        let metaStamp: number | undefined;
        req.onsuccess = () => {
          entry = (req.result as T) ?? null;
        };
        if (hasMeta) {
          const metaReq = tx.objectStore(PATCH_CACHE_STORE_METADATA).get(this.metaKey(key));
          metaReq.onsuccess = () => {
            const meta = metaReq.result as { lastAccessed?: number } | undefined;
            if (typeof meta?.lastAccessed === 'number') {
              metaStamp = meta.lastAccessed;
            }
          };
        }
        tx.oncomplete = () => {
          if (entry && metaStamp !== undefined && metaStamp > (entry.lastAccessed ?? 0)) {
            entry.lastAccessed = metaStamp;
          }
          resolve(entry);
        };
        req.onerror = () => resolve(null);
        tx.onerror = () => resolve(null);
        tx.onabort = () => resolve(null);
      } catch {
        resolve(null);
      }
    });
  }

  private async writeToIndexedDb(key: string, value: T, stamp: number): Promise<void> {
    const db = await this.openDb();
    if (!db) return;
    const hasMeta = db.objectStoreNames.contains(PATCH_CACHE_STORE_METADATA);
    return new Promise((resolve) => {
      try {
        const storeNames = hasMeta ? [this.storeName, PATCH_CACHE_STORE_METADATA] : this.storeName;
        const tx = db.transaction(storeNames, 'readwrite');
        tx.objectStore(this.storeName).put(value, key);
        if (hasMeta) {
          tx.objectStore(PATCH_CACHE_STORE_METADATA).put(
            { lastAccessed: stamp },
            this.metaKey(key),
          );
        }
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
        tx.onabort = () => resolve();
      } catch {
        resolve();
      }
    });
  }

  private async deleteFromIndexedDb(key: string): Promise<void> {
    const db = await this.openDb();
    if (!db) return;
    const hasMeta = db.objectStoreNames.contains(PATCH_CACHE_STORE_METADATA);
    return new Promise((resolve) => {
      try {
        const storeNames = hasMeta ? [this.storeName, PATCH_CACHE_STORE_METADATA] : this.storeName;
        const tx = db.transaction(storeNames, 'readwrite');
        tx.objectStore(this.storeName).delete(key);
        if (hasMeta) {
          tx.objectStore(PATCH_CACHE_STORE_METADATA).delete(this.metaKey(key));
        }
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
        tx.onabort = () => resolve();
      } catch {
        resolve();
      }
    });
  }

  /**
   * Bound the persistent store to `maxEntries`, deleting the least-recently-used
   * rows first. Ranks entries using the maximum of session `accessOrder`,
   * persisted `access_metadata` stamps, and the initial `lastAccessed` stamp.
   */
  private async pruneIndexedDb(): Promise<void> {
    const db = await this.openDb();
    if (!db) return;
    const hasMeta = db.objectStoreNames.contains(PATCH_CACHE_STORE_METADATA);

    await new Promise<void>((resolve) => {
      try {
        const storeNames = hasMeta ? [this.storeName, PATCH_CACHE_STORE_METADATA] : this.storeName;
        const tx = db.transaction(storeNames, 'readwrite');
        const store = tx.objectStore(this.storeName);
        const metaStore = hasMeta ? tx.objectStore(PATCH_CACHE_STORE_METADATA) : null;
        const persistedMeta = new Map<string, number>();
        const rows: Array<{ key: IDBValidKey; keyStr: string; fallbackStamp: number }> = [];

        const scanMainStore = () => {
          const cursorReq = store.openCursor();
          cursorReq.onsuccess = () => {
            const cursor = cursorReq.result;
            if (!cursor) {
              if (rows.length > this.maxEntries) {
                const ranked = rows.map((r) => ({
                  key: r.key,
                  keyStr: r.keyStr,
                  stamp: Math.max(
                    this.accessOrder.get(r.keyStr) ?? 0,
                    persistedMeta.get(r.keyStr) ?? 0,
                    r.fallbackStamp,
                  ),
                }));
                ranked.sort((a, b) => a.stamp - b.stamp);
                const excess = ranked.length - this.maxEntries;
                for (let i = 0; i < excess; i += 1) {
                  store.delete(ranked[i].key);
                  metaStore?.delete(this.metaKey(ranked[i].keyStr));
                  this.accessOrder.delete(ranked[i].keyStr);
                  this.lastPersistedTouchMs.delete(ranked[i].keyStr);
                }
              }
              return;
            }

            const keyStr = String(cursor.key);
            const value = cursor.value as Partial<LruTimestampedEntry> | null;
            const fallbackStamp = value?.lastAccessed ?? value?.storedAt ?? 0;
            rows.push({ key: cursor.key, keyStr, fallbackStamp });
            cursor.continue();
          };
        };

        if (metaStore) {
          const prefix = `${this.storeName}:`;
          const metaCursorReq = metaStore.openCursor();
          metaCursorReq.onsuccess = () => {
            const mCursor = metaCursorReq.result;
            if (!mCursor) {
              scanMainStore();
              return;
            }
            const mKey = String(mCursor.key);
            if (mKey.startsWith(prefix)) {
              const val = mCursor.value as { lastAccessed?: number } | null;
              if (typeof val?.lastAccessed === 'number') {
                persistedMeta.set(mKey.slice(prefix.length), val.lastAccessed);
              }
            }
            mCursor.continue();
          };
        } else {
          scanMainStore();
        }

        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
        tx.onabort = () => resolve();
      } catch {
        resolve();
      }
    });
  }
}

/**
 * Two-tier client cache managing sky patch binary bundles and catalog overlays
 * across an in-memory LRU tier and persistent browser IndexedDB storage.
 */
export class ClientPatchCache {
  private readonly maxEntries: number;
  private accessClock = 0;
  private reportedPatchHits = 0;
  private reportedCatalogHits = 0;
  private dbPromise: Promise<IDBDatabase | null> | null = null;
  private readonly patchStore: TieredLruStore<CachedSkyPatchBundle>;
  private readonly catalogStore: TieredLruStore<CatalogCacheEntry>;

  /**
   * Construct a {@link ClientPatchCache} with a shared per-store LRU capacity.
   *
   * @param maxEntries - Maximum number of entries retained per store.
   */
  constructor(
    maxEntries: number = DEFAULT_MAX_MEMORY_PATCHES,
    ttlMs: number = DEFAULT_CLIENT_PATCH_TTL_MS,
    lastAccessUpdateIntervalMs: number = DEFAULT_LAST_ACCESS_UPDATE_INTERVAL_MS,
  ) {
    this.maxEntries = Number.isFinite(maxEntries)
      ? Math.max(0, Math.floor(maxEntries))
      : DEFAULT_MAX_MEMORY_PATCHES;

    const nextAccessStamp = () => this.nextAccessStamp();
    const openDb = () => this.openDb();

    this.patchStore = new TieredLruStore<CachedSkyPatchBundle>({
      storeName: PATCH_CACHE_STORE_PATCHES,
      maxEntries: this.maxEntries,
      ttlMs,
      lastAccessUpdateIntervalMs,
      nextAccessStamp,
      openDb,
    });
    this.catalogStore = new TieredLruStore<CatalogCacheEntry>({
      storeName: PATCH_CACHE_STORE_CATALOGS,
      maxEntries: this.maxEntries,
      ttlMs,
      lastAccessUpdateIntervalMs,
      nextAccessStamp,
      openDb,
    });
  }

  // -------------------------------------------------------------------------
  // Sky patch bundle — Tier 1 + Tier 2
  // -------------------------------------------------------------------------

  /**
   * Retrieve a cached sky patch bundle from memory or IndexedDB.
   *
   * @param cacheKey - Canonical preset or grid key.
   * @returns Cached bundle if present, otherwise `null`.
   */
  public getPatch(cacheKey: string): Promise<CachedSkyPatchBundle | null> {
    return this.patchStore.get(cacheKey);
  }

  /**
   * Memory-only synchronous lookup (no promise, no IndexedDB). Useful for
   * 60 FPS render loops that must never await storage.
   *
   * @param cacheKey - Canonical preset or grid key.
   * @returns Cached bundle from Tier 1 memory, or `null`.
   */
  public getPatchSync(cacheKey: string): CachedSkyPatchBundle | null {
    return this.patchStore.getSync(cacheKey);
  }

  /**
   * Check whether a sky patch bundle exists in memory or IndexedDB.
   *
   * @param cacheKey - Canonical preset or grid key.
   * @returns `true` if cached in either tier.
   */
  public hasPatch(cacheKey: string): Promise<boolean> {
    return this.patchStore.has(cacheKey);
  }

  /**
   * Persist a sky patch bundle in both Tier 1 memory and Tier 2 IndexedDB.
   *
   * @param bundle - Decoded patch bundle to store.
   */
  public putPatch(bundle: CachedSkyPatchBundle): Promise<void> {
    return this.patchStore.put(bundle.cacheKey, bundle);
  }

  /**
   * Delete a sky patch bundle from both memory and IndexedDB.
   *
   * @param cacheKey - Canonical preset or grid key.
   */
  public deletePatch(cacheKey: string): Promise<void> {
    return this.patchStore.delete(cacheKey);
  }

  /**
   * Return the cached patch, or invoke `loader` exactly once on a miss and cache
   * its result. A warm cache therefore performs **zero network requests**.
   *
   * @param cacheKey - Canonical preset or grid key.
   * @param loader - Async loader invoked only on a cache miss.
   * @returns Cached or newly loaded bundle, or `null` if `loader` returned `null`.
   */
  public async getOrFetchPatch(
    cacheKey: string,
    loader: () => Promise<SkyPatchBundleInput | null>,
  ): Promise<CachedSkyPatchBundle | null> {
    const cached = await this.getPatch(cacheKey);
    if (cached) return cached;

    const loaded = await loader();
    if (!loaded) return null;

    const entry: CachedSkyPatchBundle = {
      ...loaded,
      cacheKey,
      storedAt: loaded.storedAt || Date.now(),
      lastAccessed: this.nextAccessStamp(),
    };
    await this.putPatch(entry);
    return entry;
  }

  // -------------------------------------------------------------------------
  // Catalog overlays — Tier 1 + Tier 2
  // -------------------------------------------------------------------------

  /**
   * Retrieve cached catalog overlays for a quantized `gridKey`.
   *
   * @param gridKey - Canonical quantized grid key.
   * @returns Cached {@link CatalogsResponse} if present, otherwise `null`.
   */
  public async getCatalogs(gridKey: string): Promise<CatalogsResponse | null> {
    const entry = await this.catalogStore.get(gridKey);
    return entry ? entry.value : null;
  }

  /**
   * Check whether catalog overlays for `gridKey` exist in memory or IndexedDB.
   *
   * @param gridKey - Canonical quantized grid key.
   * @returns `true` if cached in either tier.
   */
  public hasCatalogs(gridKey: string): Promise<boolean> {
    return this.catalogStore.has(gridKey);
  }

  /**
   * Persist catalog overlays for `gridKey` in both memory and IndexedDB.
   *
   * @param gridKey - Canonical quantized grid key.
   * @param catalogs - Stage A catalog response payload.
   * @param expiresAt - Optional passive expiry timestamp (ms) synced from backend headers.
   */
  public putCatalogs(
    gridKey: string,
    catalogs: CatalogsResponse,
    expiresAt?: number,
  ): Promise<void> {
    const now = Date.now();
    return this.catalogStore.put(gridKey, {
      value: catalogs,
      storedAt: now,
      lastAccessed: now,
      ...(expiresAt !== undefined ? { expiresAt } : {}),
    });
  }

  /**
   * Delete cached catalog overlays for `gridKey` from memory and IndexedDB.
   *
   * @param gridKey - Canonical quantized grid key.
   */
  public deleteCatalogs(gridKey: string): Promise<void> {
    return this.catalogStore.delete(gridKey);
  }

  /**
   * Return cached catalogs, or load and cache them once on a miss.
   *
   * @param gridKey - Canonical quantized grid key.
   * @param loader - Async loader invoked only on a cache miss.
   * @returns Cached or newly loaded {@link CatalogsResponse}, or `null`.
   */
  public async getOrFetchCatalogs(
    gridKey: string,
    loader: () => Promise<CatalogsResponse | null>,
  ): Promise<CatalogsResponse | null> {
    const cached = await this.getCatalogs(gridKey);
    if (cached) return cached;

    const loaded = await loader();
    if (!loaded) return null;
    await this.putCatalogs(gridKey, loaded);
    return loaded;
  }

  // -------------------------------------------------------------------------
  // Housekeeping & diagnostics
  // -------------------------------------------------------------------------

  /** Clear all Tier 1 in-memory patch and catalog caches. */
  public clearMemory(): void {
    this.patchStore.clearMemory();
    this.catalogStore.clearMemory();
  }

  /** Clear both tiers (memory + persistent IndexedDB stores). */
  public async clearAll(): Promise<void> {
    this.clearMemory();
    const db = await this.openDb();
    if (!db) return;
    const hasMeta = db.objectStoreNames.contains(PATCH_CACHE_STORE_METADATA);
    await new Promise<void>((resolve) => {
      try {
        const stores = hasMeta
          ? [PATCH_CACHE_STORE_PATCHES, PATCH_CACHE_STORE_CATALOGS, PATCH_CACHE_STORE_METADATA]
          : [PATCH_CACHE_STORE_PATCHES, PATCH_CACHE_STORE_CATALOGS];
        const tx = db.transaction(stores, 'readwrite');
        tx.objectStore(PATCH_CACHE_STORE_PATCHES).clear();
        tx.objectStore(PATCH_CACHE_STORE_CATALOGS).clear();
        if (hasMeta) {
          tx.objectStore(PATCH_CACHE_STORE_METADATA).clear();
        }
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
        tx.onabort = () => resolve();
      } catch {
        resolve();
      }
    });
  }

  /** Current entry counts resident in Tier 1 memory. */
  public get size(): { patches: number; catalogs: number } {
    return {
      patches: this.patchStore.memorySize,
      catalogs: this.catalogStore.memorySize,
    };
  }

  /** Maximum number of entries retained per store before LRU eviction. */
  public get capacity(): number {
    return this.maxEntries;
  }

  /**
   * Return hit/miss counters and Tier 1 occupancy statistics.
   *
   * @returns Snapshot of cache occupancy and hit/miss counters.
   */
  public getStats(): ClientPatchCacheStats {
    return {
      memoryPatches: this.patchStore.memorySize,
      memoryCatalogs: this.catalogStore.memorySize,
      maxEntries: this.maxEntries,
      indexedDbAvailable: this.isIndexedDbAvailable(),
      patchHits: this.patchStore.hitCount,
      patchMisses: this.patchStore.missCount,
      catalogHits: this.catalogStore.hitCount,
      catalogMisses: this.catalogStore.missCount,
    };
  }

  /**
   * Consume unsent local cache hit deltas for piggybacked `X-Cache-Delta` telemetry.
   *
   * Returns `null` when both deltas are zero so cold requests emit no extra headers.
   */
  public consumeTelemetryDeltaHeader(): string | null {
    const pDelta = Math.max(0, this.patchStore.hitCount - this.reportedPatchHits);
    const cDelta = Math.max(0, this.catalogStore.hitCount - this.reportedCatalogHits);
    this.reportedPatchHits = this.patchStore.hitCount;
    this.reportedCatalogHits = this.catalogStore.hitCount;
    if (pDelta === 0 && cDelta === 0) {
      return null;
    }
    return `p=${pDelta},c=${cDelta}`;
  }

  /**
   * True only when the browser exposes a usable IndexedDB implementation.
   *
   * @returns Whether persistent IndexedDB storage is available.
   */
  public isPersistentStorageAvailable(): boolean {
    return this.isIndexedDbAvailable();
  }

  private nextAccessStamp(): number {
    this.accessClock = Math.max(Date.now(), this.accessClock + 1);
    return this.accessClock;
  }

  private isIndexedDbAvailable(): boolean {
    return (
      typeof globalThis !== 'undefined' &&
      'indexedDB' in globalThis &&
      globalThis.indexedDB !== null &&
      globalThis.indexedDB !== undefined
    );
  }

  private openDb(): Promise<IDBDatabase | null> {
    if (!this.isIndexedDbAvailable()) {
      return Promise.resolve(null);
    }
    if (this.dbPromise) {
      return this.dbPromise;
    }
    this.dbPromise = new Promise((resolve) => {
      try {
        const req = globalThis.indexedDB.open(PATCH_CACHE_DB_NAME, PATCH_CACHE_DB_VERSION);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(PATCH_CACHE_STORE_PATCHES)) {
            db.createObjectStore(PATCH_CACHE_STORE_PATCHES);
          }
          if (!db.objectStoreNames.contains(PATCH_CACHE_STORE_CATALOGS)) {
            db.createObjectStore(PATCH_CACHE_STORE_CATALOGS);
          }
          if (!db.objectStoreNames.contains(PATCH_CACHE_STORE_METADATA)) {
            db.createObjectStore(PATCH_CACHE_STORE_METADATA);
          }
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => resolve(null);
        req.onblocked = () => resolve(null);
      } catch {
        resolve(null);
      }
    });
    return this.dbPromise;
  }
}

/** Shared singleton client patch cache instance used by the observatory UI. */
export const defaultClientPatchCache = new ClientPatchCache();
