import { reasons } from "./conditions";
import { ResearchScope } from "./BatchEditor";
import { Install } from "./Install";
import { PhoneAdmin } from "./PhoneAdmin";
import { Backlinks } from "./Papers";
import { useState } from "react";
import {
  Archive,
  FolderPlus,
  GitBranch,
  Plus,
  ShieldCheck,
} from "lucide-react";
import type { Recovery, Registration, Root, Workspace } from "./types";
import {
  Back,
  Badge,
  Diagnostic,
  Empty,
  ID,
  label,
  short,
  time,
  Title,
} from "./ui";

function Scope({ root }: { root: Root }) {
  const s = root.spec;
  return (
    <dl>
      <dt>프로젝트 루트</dt>
      <dd className="mono">{s.root || "PC에 등록된 범위"}</dd>
      <dt>작업 폴더</dt>
      <dd className="mono">{s.cwd}</dd>
      <dt>브랜치</dt>
      <dd>{root.proof.branch || "Git 없음"}</dd>
      <dt>파일</dt>
      <dd className="mono">{s.files.join(", ")}</dd>
      <dt>지침</dt>
      <dd>
        {Object.entries(root.proof.instructions).map(([k, h]) => (
          <div key={k}>
            {k} · {short(h)}
          </div>
        ))}
        {!Object.keys(root.proof.instructions).length && "없음"}
      </dd>
      <dt>작업 계정</dt>
      <dd>
        {s.simulation ? "격리된 모의 계정" : "사용 안 함"} · 실제 연결은 별도
        설정
      </dd>
      <dt>실행 양식</dt>
      <dd>
        {s.entry
          ? (s.research ? "연구용 · " : "Python 3.14 · ") + s.entry
          : "실행 안 함"}
      </dd>
      {s.entry && (
        <>
          <ResearchScope spec={s} />
          {s.research && (
            <>
              <dt>명령과 기본값</dt>
              <dd>
                <pre>{JSON.stringify(s.research, null, 2)}</pre>
              </dd>
              <dt>등록 후 권한</dt>
              <dd>
                등록 기기에서{" "}
                {s.research.editable_arguments ? "명령 인자·" : ""}
                변수·시드·한도를 정하고{" "}
                {s.gpu_uuid ? "CPU 또는 지정 GPU" : "CPU"} 실행을 제출할 수
                있습니다. 묶음별 추가 허용은 없습니다.
              </dd>
            </>
          )}
          {s.training_environment && (
            <>
              <dt>학습 환경</dt>
              <dd>PyTorch {s.training_environment.torch} · 고정 시드 17</dd>
              <dt>잠금 해시</dt>
              <dd className="mono">{s.training_environment.lock}</dd>
              <dt>상한</dt>
              <dd>
                {s.training_environment.timeout_s}초
                {s.training === "cuda"
                  ? " · 1 GiB VRAM 감시 · 두 조건 전용"
                  : ""}
              </dd>
            </>
          )}
          <dt>변수</dt>
          <dd>{JSON.stringify(s.parameters)}</dd>
          <dt>데이터</dt>
          <dd>
            {s.dataset} · {s.split} · {s.data.join(", ") || "선택 없음"}
          </dd>
          <dt>평가</dt>
          <dd>{JSON.stringify(s.evaluation)}</dd>
          <dt>장치</dt>
          <dd>{s.gpu_uuid || "CPU"}</dd>
        </>
      )}
    </dl>
  );
}
function ArchiveButton({
  w,
  p,
  disabled,
}: {
  w: Workspace;
  p: Registration;
  disabled?: boolean;
}) {
  return (
    <button
      disabled={disabled}
      onClick={async () => {
        if (
          !confirm(
            "‘" +
              p.name +
              "’ (" +
              short(p.project_id) +
              ")의 새 작업은 차단되고 원본과 기록은 보존됩니다. 보관할까요?",
          )
        )
          return;
        if (await w.write("/projects/" + p.project_id + "/archive", p.version))
          w.go({ page: "home", history: true });
      }}
    >
      <Archive />
      보관
    </button>
  );
}

function RecoverRegistration({ w, p }: { w: Workspace; p: Recovery }) {
  const runs = w.snap.queue?.filter((r) => r.project_id === p.project_id) ?? [];
  const { conversation: c, task, plans = [] } = p;
  const stop = (path: string, version: number, question: string) => {
    if (confirm("‘" + p.name + "’ (" + short(p.project_id) + ") " + question))
      void w.write(path, version, {
        project_id: p.project_id,
        registration_version: p.version,
      });
  };
  return (
    <section className="panel" id={"recovery-" + p.project_id}>
      <Title title={p.name}>
        <ID value={p.project_id} name="프로젝트" />
      </Title>
      <Diagnostic code={p.reason} />
      <dl>
        <dt>등록 당시 경로</dt>
        <dd className="mono">{p.registered_root}</dd>
      </dl>
      <p>
        원래 폴더와 지침을 복구했다면 등록 상태를 다시 확인하세요. 이 등록을 더
        쓰지 않으려면 대화와 대기 중인 실행을 정리한 뒤 보관하세요. 원본은
        그대로 남습니다.
      </p>
      {c && (
        <div className="row">
          <ID value={c.conversation_id} name="대화" />
          <Badge state={c.state} />
          {task && <ID value={task.task_id} name="작업" />}
          {task && ["queued", "starting", "running"].includes(task.state) && (
            <button
              onClick={() =>
                stop(
                  "/tasks/" + task.task_id + "/interrupt",
                  task.control_version,
                  "작업 " +
                    short(task.task_id) +
                    "을 중단하고 미전송 결정을 취소할까요? 이미 전달된 결정은 되돌릴 수 없습니다.",
                )
              }
            >
              작업 중단
            </button>
          )}
          {["idle", "blocked"].includes(c.state) && (
            <button
              onClick={() =>
                stop(
                  "/conversations/" + c.conversation_id + "/close",
                  c.version,
                  "대화 " +
                    short(c.conversation_id) +
                    "의 종료를 확인한 뒤 사본을 봉인할까요?",
                )
              }
            >
              대화 닫기
            </button>
          )}
        </div>
      )}
      {plans.map((plan) => (
        <div className="row" key={plan.gpu_plan_id}>
          <b>{plan.name}</b>
          <ID value={plan.gpu_plan_id} name="GPU 계획" />
          <Badge state={plan.state} />
          <button
            onClick={() => {
              if (
                confirm(
                  "GPU 계획 " +
                    short(plan.gpu_plan_id) +
                    "을 중지할까요? 이 계획의 남은 시험과 본 실행도 중지합니다. 이미 시작한 실행은 종료까지 추적합니다.",
                )
              )
                void w.write(
                  "/gpu-plans/" + plan.gpu_plan_id + "/stop",
                  plan.version,
                  {
                    consent_hash: plan.consent_hash,
                  },
                );
            }}
          >
            GPU 계획 중지
          </button>
        </div>
      ))}
      {runs.map((r) => (
        <div className="row" key={r.run_id}>
          <b>{r.name}</b>
          <ID value={r.run_id} name="실행" />
          <Badge state={r.state} />
          {plans.some((plan) => plan.run_id === r.run_id) ? (
            <small>위 GPU 계획에서 추가 실행을 중지할 수 있습니다.</small>
          ) : ["held", "queued"].includes(r.state) ? (
            <button
              onClick={() =>
                stop(
                  "/runs/" + r.run_id + "/cancel",
                  r.version,
                  "실행 " +
                    short(r.run_id) +
                    "을 취소할까요? 이 결과에 의존하는 조건도 건너뜁니다.",
                )
              }
            >
              미예약 실행 취소
            </button>
          ) : (
            <small>
              작업자가 이 실행의 종료를 확인해야 보관할 수 있습니다.
            </small>
          )}
        </div>
      ))}
      {(c || runs.length > 0) && w.me.worker !== "present" && (
        <p>
          작업자 연결을 확인하세요. 대화 봉인과 실행 종료 확인에는 작업자가
          필요합니다.
        </p>
      )}
      <div className="actions">
        <button onClick={w.refresh}>등록 상태 다시 확인</button>
        <ArchiveButton
          w={w}
          p={p}
          disabled={!!c || runs.length > 0 || plans.length > 0}
        />
      </div>
    </section>
  );
}

export function Admin({ w }: { w: Workspace }) {
  const { snap, write } = w;
  if (w.me.role !== "admin") return <Empty title="PC 관리 권한이 필요합니다" />;
  return (
    <>
      {!!snap.recovery?.length && <Title title="등록 확인 필요" />}
      {snap.recovery?.map((p) => (
        <RecoverRegistration key={p.project_id} p={p} w={w} />
      ))}
      <Title
        title="등록 후보"
        detail="로컬에서 지정한 범위만 승인할 수 있습니다."
      />
      {!snap.roots?.length && (
        <Empty title="새 등록 후보가 없습니다">
          <p>
            PC에서 <code>python -m airm allow</code>에 설정 파일을 지정하세요.
          </p>
        </Empty>
      )}
      {snap.roots?.map((r) => (
        <section className="panel" key={r.root_id}>
          <Title title={r.name} />
          <Scope root={r} />
          <button
            className="primary"
            onClick={async () => {
              const res = await write("/projects", snap.projects_version, {
                root_id: r.root_id,
                scope_hash: r.scope_hash,
              });
              if (res) w.go({ page: "home", project: res.project_id });
            }}
          >
            <FolderPlus />
            지침과 범위 확인 후 등록
          </button>
        </section>
      ))}
      <PhoneAdmin w={w} />
      <Title title="로그인 기기" />
      <section className="panel">
        {snap.devices?.map((d) => (
          <div className="row" key={d.device_id}>
            <div>
              <b>{d.name}</b> <ID value={d.device_id} name="기기" />
              <small>
                {d.role === "admin" ? "PC 관리자" : "모바일"} ·{" "}
                {d.revoked_at
                  ? "철회됨 " + time(d.revoked_at)
                  : "세션 기한 " + time(d.expires_at)}
              </small>
            </div>
            {d.role === "mobile" && !d.revoked_at && (
              <button
                className="warning"
                onClick={() => {
                  if (
                    confirm(
                      d.name +
                        " (" +
                        short(d.device_id) +
                        ") 기기 자격과 모든 세션·구독을 철회하고 미전송 응답과 미시작 실행을 차단합니다. 계속할까요?",
                    )
                  )
                    void write(
                      "/devices/" + d.device_id + "/revoke",
                      d.version,
                    );
                }}
              >
                기기 철회
              </button>
            )}
          </div>
        ))}
        {snap.devices?.some((d) => d.role === "mobile" && !d.revoked_at) && (
          <details>
            <summary>분실한 기기를 구분할 수 없을 때</summary>
            <p>
              모든 모바일 기기의 로그인 자격·세션·구독을 폐기합니다. 모바일에서
              아직 위임하지 않은 작업과 결정도 차단됩니다. 새 기기는 PC에서 다시
              발급합니다.
            </p>
            <button
              className="warning"
              onClick={() => {
                if (
                  confirm(
                    "목록에 있는 모바일 기기를 모두 철회할까요? PC 관리자 자격은 유지됩니다.",
                  )
                )
                  void write("/devices/revoke-mobile", snap.devices_version!);
              }}
            >
              모바일 기기 전체 철회
            </button>
          </details>
        )}
      </section>
      <Title title="실행 환경" />
      <section className="panel">
        <dl>
          <dt>부팅 ID</dt>
          <dd className="mono">{snap.boot_id}</dd>
          <dt>대기열 버전</dt>
          <dd>{snap.queue_version}</dd>
          <dt>현재 슬롯</dt>
          <dd>{snap.slot || "비어 있음"}</dd>
        </dl>
        {snap.queue
          ?.filter(
            (r) => !snap.recovery?.some((p) => p.project_id === r.project_id),
          )
          .map((r) => (
            <div className="row" key={r.run_id}>
              <b>{r.name}</b>
              <small>{label(r.state)}</small>
              {r.reason && (
                <Diagnostic code={r.reason} message={reasons[r.reason]} />
              )}
              <button
                onClick={() =>
                  w.go({
                    page: "experiments",
                    project: r.project_id,
                    id: r.run_id,
                  })
                }
              >
                실행 확인
              </button>
            </div>
          ))}
        {snap.paused && (
          <button
            disabled={!!snap.slot}
            onClick={() => {
              if (
                confirm(
                  "현재 부팅 환경, 장치와 남은 목록을 확인했습니다. 미예약 대기열 배정을 재개할까요?",
                )
              )
                void write("/queue/resume", snap.queue_version!, {
                  boot_id: snap.boot_id,
                });
            }}
          >
            대기열 재개
          </button>
        )}
      </section>
    </>
  );
}

export function Settings({ w }: { w: Workspace }) {
  return (
    <div className="settings-grid">
      <section className="panel device">
        <h3>
          <ShieldCheck /> {w.me.name}
        </h3>
        <dl>
          <dt>권한</dt>
          <dd>{w.me.role === "admin" ? "PC 관리자" : "등록 기기"}</dd>
          <dt>접속</dt>
          <dd>{w.me.private ? "사설 HTTPS" : "이 PC의 루프백"}</dd>
          <dt>작업자</dt>
          <dd>
            {w.me.worker === "present"
              ? "프로세스 확인"
              : w.me.worker === "stopped"
                ? "정지"
                : "확인 불가"}
          </dd>
          <dt>유휴 기한</dt>
          <dd>{time(w.me.idle_until)}</dd>
          <dt>세션 종료</dt>
          <dd>{time(w.me.expires_at)}</dd>
          <dt>실제 Codex</dt>
          <dd>
            {w.me.codex_worker ? (
              "전용 작업자 준비 · 프로젝트별 동의 적용"
            ) : w.me.codex_failure ? (
              <Diagnostic code={w.me.codex_failure} />
            ) : (
              "꺼짐 · PC 전용 설정 필요"
            )}
          </dd>
        </dl>
        {w.me.worker !== "present" && (
          <p className="alert">
            PC 작업자를 확인하세요. 이미 시작한 실험은 별도 감독에서 실행될 수
            있습니다. 종료 여부는 실행 상세에서 확인하세요.
          </p>
        )}
        <small>
          유휴 기한이나 세션 종료 시각이 지나면 이 기기의 로그인 비밀로 다시
          인증하세요.
        </small>
        <div className="actions">
          <button onClick={() => void w.write("/logout", w.me.version)}>
            로그아웃
          </button>
          {w.me.role === "admin" && (
            <button onClick={() => w.go({ page: "admin" })}>
              PC 관리 열기
            </button>
          )}
        </div>
      </section>
      <Install w={w} />
    </div>
  );
}

export function Code({ w }: { w: Workspace }) {
  const p = w.snap.project!;
  const [search, setSearch] = useState("");
  const revisions = w.snap.revision
    ? [w.snap.revision]
    : w.snap.revisions?.filter((r) =>
        [
          r.manifest.commit,
          r.revision_id,
          r.content_hash,
          ...Object.keys(r.manifest.files),
        ].some((k) => k?.includes(search)),
      );
  const add = () =>
    w.write("/projects/" + p.project_id + "/revisions", p.version);
  return (
    <>
      <Title
        title="코드 버전"
        detail="커밋과 선택한 파일의 변경분을 함께 보존합니다."
      >
        {p.state === "active" && w.me.role === "admin" && (
          <button className="primary" onClick={() => void add()}>
            <Plus />
            현재 코드 등록
          </button>
        )}
      </Title>
      {w.snap.revision ? (
        <Back w={w} to={{ ...w.route, id: undefined }}>
          모든 코드 버전
        </Back>
      ) : (
        <input
          type="search"
          aria-label="코드 버전 검색"
          placeholder="전체 커밋, 버전 ID 또는 파일 경로 검색"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
      )}
      {!revisions?.length && (
        <Empty title="일치하는 코드가 없습니다">
          <p>PC에서 허용한 파일 범위를 확인하고 코드를 등록하세요.</p>
        </Empty>
      )}
      {revisions?.map((r) => (
        <section className="panel" key={r.revision_id}>
          <div className="spread">
            <h3>
              <GitBranch /> {r.manifest.branch || "로컬 사본"}
            </h3>
            <ID value={r.revision_id} name="버전" />
          </div>
          <small>{time(r.created_at)}</small>
          <div className="mono">커밋 {r.manifest.commit || "없음"}</div>
          <details>
            <summary>입력 해시</summary>
            <code>{r.content_hash}</code>
          </details>
          <details>
            <summary>
              파일과 차이 · {Object.keys(r.manifest.files).length}개
            </summary>
            {Object.entries(r.manifest.files).map(([k, h]) => (
              <p className="mono" key={k}>
                {k} · {h}
              </p>
            ))}
            {Object.entries(r.manifest.changes).map(([k, delta]) => (
              <div key={k}>
                <strong>{k}</strong>
                {Object.entries(delta).map(([stage, diff]) => (
                  <pre key={stage}>
                    {stage}
                    {"\n"}
                    {diff}
                  </pre>
                ))}
              </div>
            ))}
          </details>
          {!w.snap.revision && (
            <button
              id={"revision-" + r.revision_id}
              onClick={() => w.go({ ...w.route, id: r.revision_id })}
            >
              근거와 실행 보기
            </button>
          )}
        </section>
      ))}
      {w.snap.revision && (
        <>
          <Backlinks w={w} rows={w.snap.revision.citations} />
          <section className="panel">
            <h3>이 버전으로 시작한 실행</h3>
            {w.snap.batches
              .flatMap((b) => b.runs)
              .filter(
                (x) => x.actual_revision_id === w.route.id && x.started_at,
              )
              .map((r) => (
                <button
                  key={r.run_id}
                  id={"revision-run-" + r.run_id}
                  onClick={() =>
                    w.go({ ...w.route, page: "experiments", id: r.run_id })
                  }
                >
                  {r.name} · {r.run_id.slice(0, 8)} <Badge state={r.state} />
                </button>
              ))}
          </section>
        </>
      )}
      <Back
        w={w}
        to={{ page: "home", project: p.project_id, history: w.route.history }}
      >
        개요
      </Back>
    </>
  );
}

export function ProjectOverview({ w }: { w: Workspace }) {
  const p = w.snap.project!;
  return (
    <>
      <Title title={p.name}>
        <ID value={p.project_id} name="프로젝트" />
      </Title>
      <section className="panel">
        <details>
          <summary>프로젝트 범위와 실행 양식</summary>
          <Scope root={p} />
        </details>
        <div className="actions">
          <button
            className="primary"
            onClick={() => w.go({ ...w.route, page: "code" })}
          >
            <GitBranch />
            코드 버전 {w.snap.revisions?.length}개
          </button>
          {w.me.role === "admin" && p.state === "active" && (
            <ArchiveButton w={w} p={p} />
          )}
        </div>
      </section>
    </>
  );
}
