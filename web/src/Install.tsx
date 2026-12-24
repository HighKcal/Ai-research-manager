import { useLayoutEffect, useRef, useState } from "react";
import { Bell, BellOff, Inbox, Smartphone } from "lucide-react";
import { standalone } from "./network";
import { time } from "./ui";
import type { Workspace } from "./types";

const noticeStatus: Record<string, string> = {
  reserved: "대기",
  attempted: "전송 시도 · 결과 미확정",
  accepted: "서비스 접수 · 기기 수신 미확인",
  failed: "실패",
  discarded: "보내지 않음",
};

export function Install({ w }: { w: Workspace }) {
  const { me } = w;
  const installed = standalone();
  const [registration, setRegistration] = useState<ServiceWorkerRegistration>();
  const [permission, setPermission] = useState<
    NotificationPermission | "unavailable"
  >("Notification" in window ? Notification.permission : "unavailable");
  const [working, setWorking] = useState(false);
  const [error, setError] = useState(false);
  const [consent, setConsent] = useState(false);
  const flight = useRef<AbortController | null>(null);
  const latest = useRef(w);
  const allowed = !!me.push_key && me.private && me.role === "mobile";
  useLayoutEffect(() => {
    latest.current = w;
  }, [w]);
  useLayoutEffect(() => {
    setConsent(false);
    return () => flight.current?.abort();
  }, [
    me.generation,
    me.device_id,
    me.session_id,
    me.subscriptions_version,
    me.push_key,
    allowed,
    installed,
  ]);
  useLayoutEffect(() => {
    let current = true;
    const cancel = () => flight.current?.abort();
    window.addEventListener("offline", cancel);
    window.addEventListener("pagehide", cancel);
    document.addEventListener("visibilitychange", cancel);
    if ("serviceWorker" in navigator)
      void navigator.serviceWorker.ready
        .then((r) => {
          if (current) setRegistration(r);
        })
        .catch(() => {
          if (current) setError(true);
        });
    return () => {
      current = false;
      cancel();
      window.removeEventListener("offline", cancel);
      window.removeEventListener("pagehide", cancel);
      document.removeEventListener("visibilitychange", cancel);
    };
  }, []);
  const canAsk =
    allowed &&
    installed &&
    !!registration?.pushManager &&
    permission !== "unavailable" &&
    permission !== "denied" &&
    consent &&
    !w.busy &&
    !working;
  const subscribe = async () => {
    if (
      !canAsk ||
      !me.push_key ||
      !registration ||
      flight.current ||
      document.hidden ||
      !navigator.onLine
    )
      return;
    const action = (flight.current = new AbortController());
    const active = () =>
      !action.signal.aborted &&
      !document.hidden &&
      navigator.onLine &&
      !latest.current.busy &&
      standalone();
    setWorking(true);
    setError(false);
    try {
      const decision = await Notification.requestPermission();
      setPermission(decision);
      if (decision !== "granted" || !active()) return;
      // A 410 expires the provider endpoint. Replace it only on this explicit new opt-in.
      let expired: string | undefined;
      if (me.subscription_gone) {
        const stale = await registration.pushManager.getSubscription();
        if (!active()) return;
        if (stale) {
          expired = stale.toJSON().endpoint;
          if (!(await stale.unsubscribe())) {
            setError(true);
            return;
          }
        }
        if (!active()) return;
      }
      const sub = await registration.pushManager.subscribe({
        userVisibleOnly: true,
        applicationServerKey: me.push_key,
      });
      if (!active()) return;
      const { endpoint, keys } = sub.toJSON();
      if (
        !endpoint ||
        endpoint === expired ||
        !keys ||
        !/^https:\/\/[a-zA-Z0-9.-]+\.push\.apple\.com\//.test(endpoint)
      ) {
        setError(true);
        return;
      }
      // Polling may replace the project snapshot during the OS prompt. Use the
      // current writer only while the original session and consent still match.
      const result = await latest.current.write(
        "/subscriptions",
        me.subscriptions_version,
        {
          endpoint,
          keys,
          application_key: me.push_key,
          consent: true,
        },
      );
      if (!result && !action.signal.aborted) setError(true);
    } catch {
      setError(true);
    } finally {
      flight.current = null;
      setWorking(false);
    }
  };
  const remove = async () => {
    const sub = me.subscription;
    if (
      !sub ||
      working ||
      flight.current ||
      !confirm(
        "‘" +
          me.name +
          "’의 서버 구독을 해제할까요? 이미 전달한 알림은 회수되지 않습니다.",
      )
    )
      return;
    flight.current = new AbortController();
    setWorking(true);
    try {
      // Save the exact local subscription before the successful server write remounts this view.
      const local =
        !sub.other_origin && installed && registration?.pushManager
          ? registration.pushManager.getSubscription().catch(() => null)
          : null;
      const r = await w.write(
        "/subscriptions/" + sub.subscription_id + "/revoke",
        sub.version,
      );
      if (r) await (await local)?.unsubscribe();
    } catch {
      setError(true);
    } finally {
      flight.current = null;
      setWorking(false);
    }
  };
  return (
    <>
      <section className="panel install">
        <h3>
          <Smartphone /> 홈 화면 앱
        </h3>
        {installed ? (
          <p>홈 화면에서 실행 중입니다.</p>
        ) : (
          <p>
            등록한 iPhone에서 기존 VPN과 신뢰된 사설 HTTPS 주소를 이용하세요.
            Safari의 공유 메뉴에서 ‘홈 화면에 추가’를 선택한 뒤 앱을 열고 다시
            로그인하세요.
          </p>
        )}
        <small>
          {registration ? "서비스 워커 준비됨" : "서비스 워커 준비 여부 미확인"}{" "}
          · 오프라인에서는 자료가 가려지고 변경할 수 없습니다.
        </small>
      </section>
      <section className="panel notifications">
        <h3>
          <Bell /> 기기 알림
        </h3>
        <p>
          알림을 받지 않아도 받은함에서 요청과 처리 결과를 확인할 수 있습니다.
        </p>
        {!allowed && <small>이 접속에서는 실제 발송이 꺼져 있습니다.</small>}
        {allowed &&
          (!installed ||
            !registration?.pushManager ||
            permission === "unavailable") && (
            <small>푸시를 지원하는 홈 화면 앱에서 구독할 수 있습니다.</small>
          )}
        {permission === "denied" && (
          <p role="status">기기에서 알림 권한을 거절했습니다.</p>
        )}
        {allowed && permission === "granted" && !me.subscription && (
          <small>
            기기 권한은 허용됐습니다. 서버 구독을 완료해야 알림을 받습니다.
          </small>
        )}
        {allowed && permission === "default" && (
          <small>알림 권한을 아직 결정하지 않았습니다.</small>
        )}
        {me.subscription_gone && (
          <p role="status">
            푸시 서비스에서 구독이 만료됐습니다. 다시 구독하려면 동의 후 새로
            요청하세요.
          </p>
        )}
        {me.subscription ? (
          <>
            {me.subscription.other_origin ? (
              <p role="status">
                이전 주소의 구독으로는 여기서 알림을 보낼 수 없습니다. 서버
                구독을 해제한 뒤 이 주소에서 다시 동의해 주세요.
              </p>
            ) : (
              <small>{time(me.subscription.created_at)} 구독</small>
            )}
            <button
              className="warning"
              disabled={working}
              onClick={() => void remove()}
            >
              <BellOff />
              구독 해제
            </button>
          </>
        ) : (
          <>
            {allowed && installed && (
              <label>
                <input
                  type="checkbox"
                  checked={consent}
                  disabled={working}
                  onChange={(e) => setConsent(e.target.checked)}
                />
                이 서버에 구독 주소와 키를 보관하고 Apple에 일반 알림과 임의
                참조를 보내는 데 동의합니다. 발송 시각과 목적지가 노출될 수
                있습니다.
              </label>
            )}
            <button disabled={!canAsk} onClick={() => void subscribe()}>
              <Bell />
              알림 허용 및 구독
            </button>
          </>
        )}
        {me.last_notice && (
          <small>
            최근 알림 · {time(me.last_notice.created_at)} ·{" "}
            {noticeStatus[me.last_notice.state]}
          </small>
        )}
        {error && (
          <p className="error" role="alert">
            이 기기에서 알림을 설정할 수 없습니다. 연결과 권한을 확인하세요.
          </p>
        )}
        <button onClick={() => w.go({ page: "inbox" })}>
          <Inbox />
          받은함 열기
        </button>
      </section>
    </>
  );
}
