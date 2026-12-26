import { useEffect, useState } from "react";
import { QRCodeSVG } from "qrcode.react";
import type { Workspace } from "./types";
import { ID, Title, time } from "./ui";
import "./remote-admin.css";

const features = {
  notes: "연구 메모",
  codex: "Codex 대화·승인",
  experiments: "실험 실행",
  logs: "상세 로그",
};
type Flags = Partial<Record<keyof typeof features, boolean>>;
type Grant = { project_id: string } & Flags;
type Status = {
  state: string;
  trial?: { project_id: string; until: number } | null;
  installation: {
    device_id: string;
    expires_at: number;
    last_login: number | null;
  } | null;
  version: number;
  pair_id: string | null;
  grants: Grant[];
  send_push: boolean;
};
type Invitation = {
  pair_id: string;
  state: string;
  qr: string | null;
  digits: string | null;
  candidate: string | null;
  expires_at: number;
  server_time: number;
  grants: Grant[];
  version: number;
};
const labels: Record<string, string> = {
  missing: "원격 서비스 준비 필요",
  disabled: "원격 차단됨",
  online: "PC 연결 준비됨",
  joined: "암호화 채널 열림",
  offline: "원격 연결 불가",
  starting: "PC 준비 중",
  blocked: "배포 판본과 PC 자격 확인 필요",
  quota: "무료 한도 확인 필요",
};
function Policy({ w, service }: { w: Workspace; service: Status }) {
  const [selection, setSelection] = useState<Record<string, Flags>>(() =>
    Object.fromEntries(
      service.grants.map(({ project_id, ...flags }) => [
        project_id,
        Object.fromEntries(
          Object.entries(flags).map(([k, v]) => [k, Boolean(v)]),
        ),
      ]),
    ),
  );
  const installed = service.installation?.device_id;
  const allowed = w.snap.projects.filter(
    (p) =>
      p.state === "active" &&
      (!service.trial || p.project_id === service.trial.project_id),
  );
  const projects = allowed
    .filter((p) => selection[p.project_id])
    .map((p) => ({
      project_id: p.project_id,
      version: p.version,
      ...selection[p.project_id],
    }));
  return (
    <>
      <p>
        {installed
          ? "권한을 저장하면 현재 원격 세션이 끝납니다. 줄인 권한의 미전송 작업도 차단됩니다."
          : "연결할 프로젝트를 선택하세요. 처음에는 읽기만 허용합니다."}
      </p>
      {!allowed.length && <p>사용할 프로젝트를 먼저 등록하세요.</p>}
      {allowed.map((p) => {
        const id = p.project_id;
        const selected = selection[id];
        return (
          <div className="phone-scope" key={id}>
            <label>
              <input
                type="checkbox"
                checked={!!selected}
                onChange={(e) => {
                  const next = { ...selection };
                  if (e.target.checked) next[id] = {};
                  else delete next[id];
                  setSelection(next);
                }}
              />
              <strong>{p.name}</strong> 읽기
            </label>
            <ID value={id} name="프로젝트" />
            {selected && !service.trial && (
              <div>
                {(Object.keys(features) as (keyof Flags)[]).map((f) => (
                  <label key={f}>
                    <input
                      type="checkbox"
                      checked={!!selected[f]}
                      onChange={(e) =>
                        setSelection({
                          ...selection,
                          [id]: { ...selected, [f]: e.target.checked },
                        })
                      }
                    />
                    {features[f]}
                  </label>
                ))}
              </div>
            )}
          </div>
        );
      })}
      <button
        type="button"
        className="primary"
        disabled={
          w.busy ||
          !projects.length ||
          (!installed && service.state !== "online")
        }
        onClick={() =>
          void w.write(
            installed
              ? "/remote/devices/" + installed + "/grants"
              : "/remote/pairs",
            service.version,
            { projects },
          )
        }
      >
        {installed ? "권한 저장" : "내 iPhone 연결"}
      </button>
    </>
  );
}

function Pair({ w, pair }: { w: Workspace; pair: Invitation }) {
  const url = "/remote/pairs/" + pair.pair_id;
  return (
    <>
      <p>
        {pair.grants
          .map((g) =>
            [
              w.snap.projects.find((p) => p.project_id === g.project_id)
                ?.name ?? g.project_id,
              "읽기",
              ...(Object.keys(features) as (keyof Flags)[])
                .filter((k) => g[k])
                .map((k) => features[k]),
            ].join(" · "),
          )
          .join(" / ")}
      </p>
      <div className="phone-pair">
        {pair.qr && (
          <QRCodeSVG
            value={pair.qr}
            size={232}
            marginSize={4}
            level="M"
            title="내 iPhone 연결 QR"
          />
        )}
        <div>
          {pair.digits ? (
            <>
              <p>내 iPhone에 표시된 숫자와 비교하세요.</p>
              <strong className="phone-digits">{pair.digits}</strong>
              <p>다르거나 모르는 기기라면 초대를 취소하세요.</p>
              {pair.state === "pending_pc" ? (
                <button
                  className="primary"
                  disabled={w.busy}
                  onClick={() =>
                    void w.write(url + "/confirm", pair.version, {
                      candidate: pair.candidate,
                    })
                  }
                >
                  이 iPhone 연결
                </button>
              ) : (
                <p>iPhone에서 패스키를 만들어 주세요.</p>
              )}
            </>
          ) : pair.qr ? (
            <>
              <b>iPhone 카메라로 스캔하세요</b>
              <p>
                Safari의 공유 메뉴에서 홈 화면에 추가한 뒤 AIRM 아이콘을 여세요.
              </p>
            </>
          ) : (
            <p>연결 준비 중</p>
          )}
          <p>
            초대 만료까지{" "}
            {Math.max(
              0,
              Math.ceil((pair.expires_at - pair.server_time) / 1000),
            )}
            초
          </p>
          <button
            type="button"
            disabled={w.busy}
            onClick={() => void w.write(url + "/cancel", pair.version)}
          >
            초대 취소
          </button>
        </div>
      </div>
    </>
  );
}

export function PhoneAdmin({ w }: { w: Workspace }) {
  const [service, setService] = useState<Status>();
  const [pair, setPair] = useState<Invitation>();
  const { readExtra } = w;
  useEffect(() => {
    const controller = new AbortController();
    const signal = controller.signal;
    let timer = 0;
    const check = async () => {
      let ms = 3000;
      try {
        if (document.hidden) return;
        const status = await readExtra<Status>("/remote/status", signal);
        if (signal.aborted) return;
        const info = status.pair_id
          ? await readExtra<Invitation>(
              "/remote/pairs/" + status.pair_id,
              signal,
            )
          : undefined;
        if (signal.aborted) return;
        setService(status);
        setPair(info);
        if (info) ms = 900;
      } catch {
        if (!signal.aborted) {
          setService(undefined);
          setPair(undefined);
        }
      } finally {
        if (!signal.aborted) timer = window.setTimeout(check, ms);
      }
    };
    void check();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [readExtra, w.snap.devices_version]);
  return (
    <section className="panel">
      <Title
        title="내 iPhone"
        detail={service ? labels[service.state] : "원격 상태 확인 중"}
      />
      {service &&
        service.state !== "missing" &&
        service.state !== "disabled" && (
          <>
            {service.trial && (
              <p>
                시험 연결 · 선택한 프로젝트 읽기만 가능 ·{" "}
                {time(service.trial.until)} 종료
              </p>
            )}
            {service.installation && (
              <>
                <p>
                  등록된 iPhone ·{" "}
                  {service.installation.last_login
                    ? "마지막 로그인 " + time(service.installation.last_login)
                    : "첫 로그인 대기"}{" "}
                  · 설치 기한 {time(service.installation.expires_at)}
                </p>
                <p>
                  PC 알림 발송 {service.send_push ? "허용" : "꺼짐"} · 기기를
                  변경하려면 로그인 기기에서 기존 iPhone을 먼저 철회하세요.
                </p>
              </>
            )}
            {pair ? (
              <Pair w={w} pair={pair} />
            ) : (
              <Policy key={service.version} w={w} service={service} />
            )}
            <button
              type="button"
              className="warning"
              disabled={w.busy}
              onClick={() => {
                if (
                  confirm(
                    "iPhone 등록과 초대를 철회하고 원격 접속과 알림을 끌까요? PC에서 이미 시작한 작업은 계속됩니다.",
                  )
                )
                  void w.write("/remote/disable", service.version);
              }}
            >
              원격 긴급 차단
            </button>
          </>
        )}
    </section>
  );
}
