import type { ReactNode } from "react";
import { createRoot } from "react-dom/client";
import {
  Camera,
  KeyRound,
  LockKeyhole,
  MonitorSmartphone,
  Share,
} from "lucide-react";
import { Link, RemoteError, type Hint } from "./link";
import {
  device,
  forget,
  generate,
  home,
  initial,
  outstanding,
  passkey,
  save,
  scan,
  sign,
  type Device,
  type Options,
} from "./identity";
import { Desk } from "./Desk";
import { Work, type Me } from "./work";
import "../style.css";
import "../review.css";
import "./mobile.css";

type Pair = {
  candidate: string;
  digits: string;
  state: string;
  options?: Options;
  next_alias?: string;
  expires_at: number;
};
const root = createRoot(document.getElementById("root")!);
const launch = initial();
let notice = launch?.ref;
let current: Work | undefined;

function card(title: string, details: ReactNode, actions?: ReactNode) {
  root.render(
    <main className="login phone">
      <div className="brand">
        <img
          src={
            document.querySelector<HTMLLinkElement>(
              'link[rel="apple-touch-icon"]',
            )?.href
          }
          alt=""
          width={32}
          height={32}
        />
        AIRM
      </div>
      <article>
        <div className="connect">
          <h1 aria-live="polite">{title}</h1>
          {details}
          {actions}
        </div>
      </article>
      <small>
        <LockKeyhole />
        PC와 홈 앱 사이 종단간 암호화
      </small>
    </main>,
  );
}

function manual(text: string) {
  card(
    "QR로 연결",
    <p>{text}</p>,
    <label className="scan">
      <Camera />
      QR 다시 읽기
      <input
        type="file"
        capture="environment"
        accept="image/*"
        onChange={async (event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (!file) return;
          try {
            const hint = await scan(file);
            if (!document.hidden) void connect(hint);
          } catch {
            manual(
              "이 PC의 QR을 읽을 수 없습니다. 화면을 밝게 하고 새 QR로 다시 시도하세요.",
            );
          }
        }}
      />
    </label>,
  );
}

let active: AbortController | undefined;
let timer = 0;
let attempt = 0;
function stop() {
  clearTimeout(timer);
  const old = active;
  active = undefined;
  current = undefined;
  old?.abort();
}
function retry() {
  attempt = 0;
  void connect();
}
function wait(text: string, retrySoon = false) {
  stop();
  const automatic =
    retrySoon && attempt < 6 && !document.hidden && navigator.onLine;
  card(
    "원격 연결 불가",
    <p>
      {text} {automatic ? "연결만 다시 시도합니다." : ""}
    </p>,
    <button type="button" className="primary" onClick={retry}>
      다시 연결
    </button>,
  );
  if (automatic) {
    const jitter = crypto.getRandomValues(new Uint16Array(1))[0] % 501;
    timer = window.setTimeout(
      () => void connect(),
      Math.min(30000, 1000 * 2 ** attempt++) + jitter,
    );
  }
}
async function reset() {
  const item = await device();
  if (item?.candidate && (await outstanding(item.candidate))) {
    card(
      "PC에서 처리 기록을 확인하세요",
      <p>결과를 확인하지 못한 조작이 있습니다. PC에서 먼저 확인하세요.</p>,
      <button onClick={retry}>다시 연결</button>,
    );
    return;
  }
  if (
    !confirm(
      "PC에서 이전 등록을 철회했나요? 이 앱의 설치 키를 지우면 기존 등록은 이 기기에서 다시 쓸 수 없습니다.",
    )
  )
    return;
  stop();
  await forget();
  manual(
    "PC에서 새 초대를 열고 QR을 읽어 주세요. 미완료 패스키는 OS 설정에서 정리할 수 있습니다.",
  );
}
function fail(error: unknown, item?: Device) {
  stop();
  if (document.hidden) return;
  if (error instanceof RemoteError) {
    if (error.message === "release_changed") {
      card(
        "앱 업데이트 필요",
        <p>
          정적 앱과 PC의 버전을 확인하세요. 미확정 작업은 다시 보내지 않습니다.
        </p>,
        <button onClick={() => location.reload()}>최신 앱 열기</button>,
      );
    } else if (error.status === 429) {
      wait("연결 한도에 도달했습니다. 잠시 후 다시 시도하세요.");
    } else if (error.status === 403 || error.status === 410) {
      const denied = error.message === "passkey";
      card(
        denied ? "패스키 확인 실패" : "등록 상태 확인 필요",
        <p>
          {denied
            ? "등록한 패스키와 기기 잠금 설정을 확인해 주세요."
            : "PC에서 초대 만료와 설치 권한을 확인하세요. 새로 연결할 때는 먼저 이전 등록을 철회하세요."}
        </p>,
        <>
          <button className="primary" onClick={retry}>
            다시 연결
          </button>
          {item && <button onClick={reset}>이 앱의 등록 정보 지우기</button>}
        </>,
      );
    } else if (error.status === 503) {
      wait(
        "PC와 네트워크 상태를 확인하세요.",
        error.message !== "connection_replaced" || !!item?.next,
      );
    } else {
      wait("현재 상태를 다시 확인하세요.");
    }
  } else if (
    error instanceof DOMException &&
    ["NotAllowedError", "AbortError"].includes(error.name)
  ) {
    wait(
      "패스키 확인이 취소됐거나 시간이 지났습니다. 작업은 제출되지 않았습니다.",
    );
  } else {
    wait("브라우저의 저장소, 패스키 및 네트워크 설정을 확인하세요.");
  }
}

function button(
  signal: AbortSignal,
  label: string,
  item: Device,
  action: () => Promise<void>,
) {
  let busy = false;
  return (
    <button
      type="button"
      className="primary"
      onClick={async (e) => {
        if (busy || signal.aborted || document.hidden) return;
        busy = true;
        e.currentTarget.disabled = true;
        try {
          await action();
        } catch (error) {
          if (!signal.aborted) fail(error, item);
        }
      }}
    >
      <KeyRound />
      {label}
    </button>
  );
}

async function enroll(
  item: Device,
  link: Link,
  challenge: string,
  signal: AbortSignal,
) {
  const pair = await link.request<Pair>("pair.begin", {
    key: item.publicKey,
    proof: await sign(item, challenge),
  });
  signal.throwIfAborted();
  item.candidate = pair.candidate;
  item.expires = pair.expires_at;
  await save(item);
  signal.throwIfAborted();
  const number = <strong className="pair-code">{pair.digits}</strong>;
  const ready = async (alias: string) => {
    signal.throwIfAborted();
    item.next = alias;
    await save(item);
    const persisted = await device();
    if (persisted?.next !== alias || persisted.candidate !== pair.candidate)
      throw Error();
    signal.throwIfAborted();
    await link.request("pair.ready", { candidate: pair.candidate, alias });
    signal.throwIfAborted();
    card(
      "PC에서 연결을 확정하세요",
      <>
        {number}
        <p>두 화면의 숫자가 같으면 PC에서 ‘이 iPhone 연결’을 누르세요.</p>
      </>,
    );
  };
  if (pair.next_alias) return ready(pair.next_alias);
  const options = pair.options;
  if (!options) throw Error();
  card(
    "PC 보안 연결 확인",
    <>
      {number}
      <p>PC와 같은 숫자인지 확인하세요. 다르면 PC에서 초대를 취소하세요.</p>
    </>,
    button(signal, "패스키 만들기", item, async () => {
      const credential = await passkey(options, true, signal);
      signal.throwIfAborted();
      const result = await link.request<{ next_alias: string }>(
        "pair.register",
        { candidate: pair.candidate, credential },
      );
      await ready(result.next_alias);
    }),
  );
}

async function enter(item: Device, link: Link, signal: AbortSignal) {
  try {
    const me = await link.request<Me>("session.me");
    signal.throwIfAborted();
    if (me.device_id !== item.candidate || me.role !== "mobile") throw Error();
    attempt = 0;
    const work = new Work(link, me, signal, retry, (error) =>
      fail(error, item),
    );
    current = work;
    root.render(<Desk work={work} />);
    work.start(notice);
    notice = undefined;
  } catch (error) {
    if (!(error instanceof RemoteError && error.status === 401)) throw error;
    const { options } = await link.request<{ options: Options }>(
      "login.options",
    );
    signal.throwIfAborted();
    card(
      "패스키로 로그인",
      <p>등록한 홈 앱을 확인했습니다. 패스키로 본인 확인을 마치세요.</p>,
      button(signal, "패스키로 로그인", item, async () => {
        const credential = await passkey(options, false, signal);
        signal.throwIfAborted();
        await link.request("login.finish", { credential });
        await enter(item, link, signal);
      }),
    );
  }
}

async function open(item: Device, signal: AbortSignal) {
  if (item.next) {
    try {
      return await Link.open({ pin: item.pin, alias: item.next }, signal);
    } catch (error) {
      if (!(error instanceof RemoteError && error.status === 403)) throw error;
    }
  }
  return Link.open(item, signal);
}

async function connect(hint?: Hint | null) {
  stop();
  if (document.hidden) return;
  if (!navigator.onLine)
    return wait("네트워크 연결 후 최신 상태를 조회하세요.");
  active = new AbortController();
  const signal = active.signal;
  card("PC 연결 중", <p>배포 버전과 PC 공개키를 확인하고 있습니다.</p>);
  let item: Device | undefined;
  try {
    item = await device();
    signal.throwIfAborted();
    if (
      item &&
      !item.active &&
      !item.next &&
      item.expires &&
      item.expires < Date.now()
    ) {
      await forget();
      item = undefined;
    }
    if (!item) {
      if (!hint)
        return manual(
          "PC의 ‘내 iPhone 연결’에서 같은 QR을 한 번 더 읽어 주세요. 사진을 서버에 보내거나 저장하지 않습니다.",
        );
      item = await generate(hint);
    }
    const { link, hello } = await open(item, signal);
    signal.throwIfAborted();
    link.onlost = (error) => {
      if (!signal.aborted) fail(error, item);
    };
    if (hello.kind === "pair") {
      if (item.active) throw new RemoteError(403, "installation_required");
      return await enroll(item, link, hello.challenge, signal);
    }
    const candidate = item.candidate;
    if (!candidate) throw new RemoteError(403, "installation_required");
    await link.request("install.prove", {
      candidate,
      proof: await sign(item, hello.challenge),
    });
    if (!item.active) {
      const result = await link.request<{ state: string }>("pair.status", {
        candidate,
      });
      if (!item.next || result.state !== "active") throw Error();
      item.alias = item.next;
      item.active = true;
      delete item.next;
      delete item.expires;
      await save(item);
    }
    signal.throwIfAborted();
    await enter(item, link, signal);
  } catch (error) {
    if (!signal.aborted) fail(error, item);
  }
}

if (!launch) {
  card(
    "연결 주소를 확인할 수 없습니다",
    <p>이 창을 닫고 PC의 ‘내 iPhone 연결’에서 QR을 다시 읽어 주세요.</p>,
  );
} else if (home()) {
  const hide = () => {
    document.documentElement.classList.add("locked");
    stop();
    card("잠김", <p>앱으로 돌아오면 현재 상태를 다시 확인합니다.</p>);
  };
  const show = () => {
    if (document.hidden) return;
    document.documentElement.classList.remove("locked");
    retry();
  };
  window.addEventListener("pagehide", hide);
  window.addEventListener("pageshow", (e) => {
    if (e.persisted) show();
  });
  window.addEventListener("offline", () =>
    wait("오프라인입니다. PC에서 시작한 작업은 계속됩니다."),
  );
  window.addEventListener("online", show);
  document.addEventListener("visibilitychange", () =>
    document.hidden ? hide() : show(),
  );
  navigator.serviceWorker?.addEventListener("message", (event) => {
    if (
      !navigator.serviceWorker.controller ||
      event.source !== navigator.serviceWorker.controller ||
      event.data?.type !== "airm.notice"
    )
      return;
    const ref = event.data.ref;
    notice =
      typeof ref === "string" && /^[0-9a-f]{32}$/.test(ref) ? ref : undefined;
    if (current && !document.hidden) {
      current.openNotice(notice);
      notice = undefined;
    }
  });
  void connect(launch.hint);
} else {
  card(
    "홈 화면에 추가",
    <>
      <p>Safari에서 공유 버튼을 누르고 ‘홈 화면에 추가’를 선택하세요.</p>
      <div className="guide">
        <Share />
        공유<span>→</span> 홈 화면에 추가
      </div>
      <p>
        <MonitorSmartphone /> 홈 화면에서 AIRM을 열어{" "}
        {launch.hint ? "패스키를 만들어 주세요." : "PC의 QR을 읽어 주세요."}
      </p>
    </>,
  );
}
if (launch && "serviceWorker" in navigator)
  void navigator.serviceWorker
    .register("/sw.js", { updateViaCache: "none" })
    .catch(() => {});
