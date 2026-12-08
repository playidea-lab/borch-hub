/**
 * **OPFS 에 관한 규칙** — 큰 화물이 새로고침마다 다시 오지 않게 하는 자리.
 *
 * ## 왜 OPFS 인가
 *
 * Cache API 는 한 항목의 크기에 제 나름의 한계가 있다. 346MB 짜리가
 * `Failed to execute 'put' on 'Cache'` 로 거부되었고(load.ts 의 주석), 그것은 **큰 화물일수록
 * 캐시가 필요한 것과 정확히 반대**였다. OPFS 는 파일이라 그 한계가 없고, 한도는 출처의
 * 저장 할당량 하나다.
 *
 * ## 열쇠는 해시다
 *
 * 파일 이름은 매니페스트의 sha256 이다. 같은 바이트는 주소가 달라도 한 벌이고, 주소가
 * 바뀌어도 다시 받지 않는다. 이름이 내용을 말하므로 **꺼낸 것을 재는 것**이 곧 이름을
 * 확인하는 일이 된다.
 *
 * ## 노드에는 OPFS 가 없다
 *
 * 그래서 `cache.test.ts` 처럼 아주 작은 가짜를 놓는다. 지키려는 것은 저장소 구현이 아니라
 * **순서**다 — 재고 나서 넣는가, 틀린 것을 빼는가, 못 넣어도 받은 것은 받은 것인가.
 */

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";

import { fetchWeights } from "../src/load.js";
import { BorchHubError, parseManifest } from "../src/manifest.js";

import { broken } from "./fixture.js";

const MANIFEST_URL = "https://registry.example/models/x/1.0.0/manifest.json";

/** 없는 이름을 열 때 진짜 OPFS 가 던지는 것. */
function notFound(name: string): DOMException {
  return new DOMException(`${name} 없음`, "NotFoundError");
}

interface FakeWritable {
  write(b: Uint8Array): Promise<void>;
  close(): Promise<void>;
  abort(): Promise<void>;
}

/** 파일 하나. 진짜 FileSystemFileHandle 에서 우리가 쓰는 둘만 흉내 낸다. */
class FakeFile {
  constructor(private readonly dir: FakeDir, private readonly name: string) {}

  async getFile(): Promise<Blob> {
    const bytes = this.dir.files.get(this.name);
    if (bytes === undefined) throw notFound(this.name);
    return new Blob([bytes as unknown as BlobPart]);
  }

  async createWritable(): Promise<FakeWritable> {
    if (this.dir.refuseWrites) throw new DOMException("할당량을 넘었습니다", "QuotaExceededError");
    // 진짜 createWritable 은 **임시 파일**에 쓰고 close 에서야 바꿔 끼운다. 그래서 쓰다
    // 실패해도 원래 자리에는 손대지 않는다 — 남는 것은 getFileHandle({create}) 가 만든
    // 빈 파일이거나, 그 사이 다른 탭이 끝까지 써 둔 파일이다.
    const parts: Uint8Array[] = [];
    return {
      write: async (b: Uint8Array) => {
        if (this.dir.otherTabWrote) this.dir.files.set(this.name, this.dir.otherTabWrote);
        if (this.dir.failMidWrite) throw new DOMException("할당량을 넘었습니다", "QuotaExceededError");
        parts.push(new Uint8Array(b));
      },
      close: async () => {
        const all = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
        let at = 0;
        for (const p of parts) { all.set(p, at); at += p.length; }
        this.dir.files.set(this.name, all);
      },
      abort: async () => { /* 진짜도 abort 하면 쓰던 것을 남기지 않는다 */ },
    };
  }
}

/** 디렉터리 하나. 하위 디렉터리는 우리 통 하나만 쓴다. */
class FakeDir {
  readonly files = new Map<string, Uint8Array>();
  readonly dirs = new Map<string, FakeDir>();
  refuseWrites = false;
  failMidWrite = false;
  /** 우리가 쓰는 도중 다른 탭이 같은 해시의 파일을 끝까지 써 두는 경합. */
  otherTabWrote: Uint8Array | null = null;

  async getDirectoryHandle(name: string, opts?: { create?: boolean }): Promise<FakeDir> {
    let d = this.dirs.get(name);
    if (d === undefined) {
      if (!opts?.create) throw notFound(name);
      d = new FakeDir();
      d.refuseWrites = this.refuseWrites;
      d.failMidWrite = this.failMidWrite;
      d.otherTabWrote = this.otherTabWrote;
      this.dirs.set(name, d);
    }
    return d;
  }

  async getFileHandle(name: string, opts?: { create?: boolean }): Promise<FakeFile> {
    if (!this.files.has(name)) {
      if (!opts?.create) throw notFound(name);
      // 진짜도 create 하는 순간 빈 파일이 생긴다.
      this.files.set(name, new Uint8Array(0));
    }
    return new FakeFile(this, name);
  }

  async removeEntry(name: string): Promise<void> {
    if (!this.files.delete(name)) throw notFound(name);
  }

  /** 우리 통 안의 파일 전부. */
  all(): Map<string, Uint8Array> {
    const out = new Map<string, Uint8Array>();
    for (const d of this.dirs.values()) for (const [k, v] of d.files) out.set(k, v);
    return out;
  }
}

/** Cache API 가 손대졌는지 보려는 통. */
class WatchBox {
  readonly kept = new Map<string, Uint8Array>();
  async match(url: string): Promise<Response | undefined> {
    const hit = this.kept.get(url);
    return hit === undefined ? undefined : new Response(hit as unknown as BodyInit);
  }
  async put(url: string, res: Response): Promise<void> {
    this.kept.set(url, new Uint8Array(await res.arrayBuffer()));
  }
  async delete(url: string): Promise<boolean> { return this.kept.delete(url); }
}

/** 검사 하나 동안만 OPFS 와 Cache API 를 놓는다. 끝나면 걷는다. */
function withStores(root: FakeDir, box: WatchBox): () => void {
  const g = globalThis as { caches?: unknown };
  const beforeCaches = g.caches;
  const beforeNav = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  g.caches = { open: async (): Promise<WatchBox> => box };
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: { storage: { getDirectory: async (): Promise<FakeDir> => root } },
  });
  return () => {
    g.caches = beforeCaches;
    if (beforeNav) Object.defineProperty(globalThis, "navigator", beforeNav);
    else delete (globalThis as { navigator?: unknown }).navigator;
  };
}

function cargo(): { bytes: Uint8Array; doc: Record<string, unknown>; sha: string } {
  const bytes = new Uint8Array(256);
  for (let i = 0; i < bytes.length; i++) bytes[i] = (i * 11) % 251;
  const sha = createHash("sha256").update(bytes).digest("hex");
  const doc = broken((d) => {
    const w = d["weights"] as Record<string, unknown>;
    w["bytes"] = bytes.length;
    w["sha256"] = sha;
  });
  return { bytes, doc, sha };
}

function serve(url: string, body: Uint8Array): { fetch: typeof fetch; calls: () => number } {
  let calls = 0;
  const f = (async (asked: RequestInfo | URL): Promise<Response> => {
    calls += 1;
    return String(asked) === url
      ? new Response(body as unknown as BodyInit, { status: 200 })
      : new Response("없음", { status: 404 });
  }) as typeof fetch;
  return { fetch: f, calls: () => calls };
}

test("OPFS 가 있으면 검사를 지난 바이트가 해시 이름으로 들어가고 Cache API 에는 두 벌을 두지 않는다", async () => {
  const { bytes, doc, sha } = cargo();
  const manifest = parseManifest(doc);
  const root = new FakeDir();
  const box = new WatchBox();
  const undo = withStores(root, box);
  try {
    await fetchWeights(manifest, MANIFEST_URL, { fetch: serve(manifest.weights.url, bytes).fetch });
    const kept = root.all();
    assert.deepEqual([...kept.keys()], [sha]);
    assert.deepEqual(kept.get(sha), bytes);
    assert.equal(box.kept.size, 0);
  } finally { undo(); }
});

test("OPFS 에 든 것은 받으러 가지 않고 꺼낸다 — 매니페스트 주소가 달라도 해시가 같으면", async () => {
  const { bytes, doc } = cargo();
  const manifest = parseManifest(doc);
  const MIRROR = "https://mirror.example/x/weights.safetensors";
  const moved = parseManifest({
    ...doc,
    weights: { ...(doc["weights"] as Record<string, unknown>), url: MIRROR },
  });
  const root = new FakeDir();
  const box = new WatchBox();
  const undo = withStores(root, box);
  try {
    await fetchWeights(manifest, MANIFEST_URL, { fetch: serve(manifest.weights.url, bytes).fetch });
    const mirror = serve(MIRROR, bytes);
    const got = await fetchWeights(moved, "https://mirror.example/x/manifest.json", { fetch: mirror.fetch });
    assert.deepEqual(got, bytes);
    assert.equal(mirror.calls(), 0, "같은 해시가 OPFS 에 있었으므로 받으러 가지 않습니다");
  } finally { undo(); }
});

test("OPFS 에서 꺼낸 것도 다시 재고, 틀렸으면 빼내서 다음 시도가 회복한다", async () => {
  const { bytes, doc, sha } = cargo();
  const manifest = parseManifest(doc);
  const root = new FakeDir();
  const undo = withStores(root, new WatchBox());
  try {
    await fetchWeights(manifest, MANIFEST_URL, { fetch: serve(manifest.weights.url, bytes).fetch });
    const dir = [...root.dirs.values()][0];
    assert.ok(dir);
    const rotten = new Uint8Array(bytes);
    rotten[5] = (rotten[5] ?? 0) ^ 0xff;
    dir.files.set(sha, rotten);

    const server = serve(manifest.weights.url, bytes);
    await assert.rejects(
      () => fetchWeights(manifest, MANIFEST_URL, { fetch: server.fetch }),
      (err: unknown) => err instanceof BorchHubError,
    );
    assert.equal(server.calls(), 0);
    assert.equal(root.all().size, 0, "틀린 파일이 남으면 같은 실패가 영원히 납니다");

    const again = await fetchWeights(manifest, MANIFEST_URL, { fetch: server.fetch });
    assert.deepEqual(again, bytes);
  } finally { undo(); }
});

test("틀린 바이트는 OPFS 에 자리를 못 잡는다", async () => {
  const { bytes, doc } = cargo();
  const manifest = parseManifest(doc);
  const wrong = new Uint8Array(bytes);
  wrong[9] = (wrong[9] ?? 0) ^ 1;
  const root = new FakeDir();
  const undo = withStores(root, new WatchBox());
  try {
    await assert.rejects(
      () => fetchWeights(manifest, MANIFEST_URL, { fetch: serve(manifest.weights.url, wrong).fetch }),
      (err: unknown) => err instanceof BorchHubError,
    );
    assert.equal(root.all().size, 0);
  } finally { undo(); }
});

test("OPFS 에 못 넣어도 받은 것은 돌려주고 쓰다 만 파일은 남기지 않는다", async () => {
  for (const how of ["refuse", "mid"] as const) {
    const { bytes, doc } = cargo();
    const manifest = parseManifest(doc);
    const root = new FakeDir();
    if (how === "refuse") root.refuseWrites = true;
    else root.failMidWrite = true;
    const undo = withStores(root, new WatchBox());
    try {
      const got = await fetchWeights(manifest, MANIFEST_URL, { fetch: serve(manifest.weights.url, bytes).fetch });
      assert.deepEqual(got, bytes, `${how}: 검사를 지난 바이트는 돌려줍니다`);
      assert.equal(root.all().size, 0, `${how}: 반쪽 파일은 다음 방문에 해시 실패를 냅니다`);
    } finally { undo(); }
  }
});

test("OPFS 에 못 넣으면 Cache API 로 물러선다 — 그쪽이 받아 주면 다음에 안 받는다", async () => {
  const { bytes, doc } = cargo();
  const manifest = parseManifest(doc);
  const root = new FakeDir();
  root.refuseWrites = true;
  const box = new WatchBox();
  const undo = withStores(root, box);
  try {
    await fetchWeights(manifest, MANIFEST_URL, { fetch: serve(manifest.weights.url, bytes).fetch });
    assert.equal(box.kept.size, 1);
  } finally { undo(); }
});

test("Cache API 에 이미 든 것은 OPFS 가 생겨도 그대로 꺼내 쓴다", async () => {
  const { bytes, doc } = cargo();
  const manifest = parseManifest(doc);
  const box = new WatchBox();
  box.kept.set(manifest.weights.url, bytes);
  const undo = withStores(new FakeDir(), box);
  try {
    const server = serve(manifest.weights.url, bytes);
    const got = await fetchWeights(manifest, MANIFEST_URL, { fetch: server.fetch });
    assert.deepEqual(got, bytes);
    assert.equal(server.calls(), 0);
  } finally { undo(); }
});

test("쓰다 실패해도 그 사이 다른 탭이 끝까지 써 둔 파일은 지우지 않는다", async () => {
  // 이름이 해시라 모든 탭이 같은 파일을 쓴다. 내 쓰기가 실패했다고 지우면 남의 온전한
  // 파일을 지운다 — 손상은 없지만 그 탭도 다음에 다시 받는다.
  const { bytes, doc, sha } = cargo();
  const manifest = parseManifest(doc);
  const root = new FakeDir();
  root.failMidWrite = true;
  root.otherTabWrote = bytes;
  const undo = withStores(root, new WatchBox());
  try {
    await fetchWeights(manifest, MANIFEST_URL, { fetch: serve(manifest.weights.url, bytes).fetch });
    assert.deepEqual(root.all().get(sha), bytes);
  } finally { undo(); }
});

test("빈 파일은 통에 없는 것으로 보고 받으러 간다 — 다른 탭이 쓰는 중이거나 쓰다 죽은 자리", async () => {
  // getFileHandle({create}) 가 내용보다 먼저 빈 파일을 만든다. 그것을 꺼낸 것으로 보면
  // 길이 검사에서 던지고, 사용자에게는 로드 실패로 보인다.
  const { bytes, doc, sha } = cargo();
  const manifest = parseManifest(doc);
  const root = new FakeDir();
  const dir = await root.getDirectoryHandle("borch-hub-v1", { create: true });
  dir.files.set(sha, new Uint8Array(0));
  const undo = withStores(root, new WatchBox());
  try {
    const server = serve(manifest.weights.url, bytes);
    const got = await fetchWeights(manifest, MANIFEST_URL, { fetch: server.fetch });
    assert.deepEqual(got, bytes);
    assert.equal(server.calls(), 1);
    assert.deepEqual(dir.files.get(sha), bytes, "받은 뒤에는 온전한 파일로 채운다");
  } finally { undo(); }
});

test("Cache API 가 열리지 않아도 OPFS 로 싣고 둔다", async () => {
  // 사생활 보호 창 등에서 caches.open 이 SecurityError 를 던진다. 통 하나의 실패가
  // 받는 일 전체의 실패가 되면 안 된다.
  const { bytes, doc, sha } = cargo();
  const manifest = parseManifest(doc);
  const root = new FakeDir();
  const undo = withStores(root, new WatchBox());
  const g = globalThis as { caches?: unknown };
  g.caches = { open: async (): Promise<never> => { throw new DOMException("막힘", "SecurityError"); } };
  try {
    const got = await fetchWeights(manifest, MANIFEST_URL, { fetch: serve(manifest.weights.url, bytes).fetch });
    assert.deepEqual(got, bytes);
    assert.deepEqual(root.all().get(sha), bytes);
  } finally { undo(); }
});

test("Cache API 에서 꺼내다 던져도 받으러 간다", async () => {
  const { bytes, doc } = cargo();
  const manifest = parseManifest(doc);
  const box = new WatchBox();
  box.match = async (): Promise<Response | undefined> => { throw new DOMException("막힘", "SecurityError"); };
  const undo = withStores(new FakeDir(), box);
  try {
    const server = serve(manifest.weights.url, bytes);
    const got = await fetchWeights(manifest, MANIFEST_URL, { fetch: server.fetch, cache: true });
    assert.deepEqual(got, bytes);
    assert.equal(server.calls(), 1);
  } finally { undo(); }
});

test("cache: false 면 OPFS 도 열지 않는다", async () => {
  const { bytes, doc } = cargo();
  const manifest = parseManifest(doc);
  const root = new FakeDir();
  const undo = withStores(root, new WatchBox());
  try {
    await fetchWeights(manifest, MANIFEST_URL, { fetch: serve(manifest.weights.url, bytes).fetch, cache: false });
    assert.equal(root.dirs.size, 0);
  } finally { undo(); }
});
