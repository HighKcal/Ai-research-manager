import { useEffect, useRef, useState } from "react";
import { Bell, BellOff, LogOut } from "lucide-react";
import { ID, time } from "../ui";
import { Facts } from "./shared";
import { home } from "./identity";
import type { Me, Work } from "./work";

export function runtime(w: Me["worker"]) {
  return w === "present" ? "가동 중" : w === "stopped" ? "꺼짐" : "상태 미확인";
}

export function DevicePanel({ work, me }: { work: Work; me: Me }) {
  const [info, setInfo] = useState("");
  const [allow, setAllow] = useState(false);
  const alive = useRef(true);
  const sending = useRef(false);
  useEffect(() => {
    alive.current = true;
    setAllow(
      home() &&
        "Notification" in window &&
        "PushManager" in window &&
        "serviceWorker" in navigator,
    );
    return () => {
      alive.current = false;
    };
  }, []);
  const active = () =>
    alive.current &&
    !work.aborted &&
    !document.hidden &&
    navigator.onLine &&
    home();
  async function enable() {
    const key = me.push_key;
    if (sending.current || !key || !active() || !allow) return;
    sending.current = true;
    setInfo("");
    try {
      const permission = await Notification.requestPermission();
      if (permission !== "granted")
        return setInfo(
          "알림 권한이 없습니다. 받은함에서 요청을 확인할 수 있습니다.",
        );
      const registration = await navigator.serviceWorker.getRegistration();
      if (!registration?.active || !active()) return;
      if (me.subscription_gone) {
        const old = await registration.pushManager.getSubscription();
        if (!active()) return;
        if (old && !(await old.unsubscribe())) throw Error();
      }
      if (!active()) return;
      const sub = await registration.pushManager.subscribe({
        userVisibleOnly: true,
        applicationServerKey: key,
      });
      const { endpoint, keys } = sub.toJSON();
      if (!active()) return;
      if (
        !keys ||
        !endpoint ||
        !/^https:\/\/[a-zA-Z0-9.-]+\.push\.apple\.com\//.test(endpoint)
      ) {
        await sub.unsubscribe();
        throw Error();
      }
      work.write("push.subscribe", {
        version: me.subscriptions_version,
        endpoint,
        keys,
        application_key: key,
        consent: true,
      });
    } catch {
      if (active())
        setInfo("iPhone 홈 앱에서 알림 권한과 구독 상태를 확인하세요.");
    } finally {
      sending.current = false;
    }
  }
  const sub = me.subscription;
  return (
    <>
      <h1>내 기기</h1>
      <Facts
        rows={[
          ["설치", me.name],
          ["등록 ID", <ID value={me.device_id} />],
          ["암호화", "PC와 홈 앱 사이 연결됨"],
          ["PC 작업자", runtime(me.worker)],
          ["유휴 기한", time(me.idle_until)],
          ["세션 기한", time(me.expires_at)],
        ]}
      />
      <section className="panel">
        <h2>요청 알림</h2>
        <p>
          {!me.push_key
            ? "PC에서 발송을 허용하지 않았습니다."
            : sub
              ? "이 홈 앱이 구독 중입니다."
              : "알림을 켜면 Apple에 발송 시각과 운영자 연락처 등이 보일 수 있습니다. 잠금 화면에는 요청이 있다는 안내만 표시합니다."}
        </p>
        <small>
          알림을 열면 최신 요청을 조회합니다. 권한을 거절해도 받은함은 사용할 수
          있습니다.
        </small>
        {sub ? (
          <button
            onClick={() =>
              work.write("push.unsubscribe", {
                subscription_id: sub.subscription_id,
                version: sub.version,
              })
            }
          >
            <BellOff />
            알림 구독 해지
          </button>
        ) : me.push_key && allow ? (
          <button onClick={enable}>
            <Bell />
            알림 허용 및 구독
          </button>
        ) : null}
        {info && <p role="status">{info}</p>}
      </section>
      <section className="panel">
        <h2>패스키와 연결</h2>
        <p>
          로그아웃하면 다시 열 때 패스키가 필요합니다. 기기 분실 시 PC의 기기
          관리에서 등록을 철회하세요.
        </p>
        <button
          onClick={() => work.write("session.logout", { version: me.version })}
        >
          <LogOut />
          로그아웃
        </button>
      </section>
    </>
  );
}
