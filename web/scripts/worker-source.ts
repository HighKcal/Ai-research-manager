// The private worker owns its route recovery. Only the public app retries the
// initial navigation, where a missed online event may have no later signal.
const remoteRecovery = `      let loading=false;
      const previous=history.state?.airmOfflineAttempt;
      const attempts=Number.isSafeInteger(previous) && previous>=0 ? previous : 0;
      function retry(manual=false){
        if(!loading && navigator.onLine && !document.hidden && (manual || attempts<6)){
          history.replaceState({airmOfflineAttempt:manual?0:attempts+1},"");
          loading=true;
          location.reload();
        }
      }
      // An offline navigation can finish after the browser's online event.
      // Keep a bounded counter through reloads. Only retry the original GET.
      if(attempts<6) setTimeout(()=>retry(),Math.min(30000,1000*2**attempts)+crypto.getRandomValues(new Uint16Array(1))[0]%501);
      document.querySelector("button").addEventListener("click",()=>retry(true));
      window.addEventListener("online",()=>retry());
      document.addEventListener("visibilitychange",()=>retry());
`;

export function workerSource(template: string, remote: boolean): string {
  const parts = template.split("      // AIRM recovery boundary\n");
  const [start, privateRecovery, end] = parts;
  if (
    parts.length !== 3 ||
    !start.includes("사설망 연결 후") ||
    !privateRecovery.trim() ||
    !end.trim()
  )
    throw Error("Missing or duplicate worker recovery block");
  if (!remote) return start + privateRecovery + end;
  return start.replace("사설망 연결 후", "원격 연결 후") + remoteRecovery + end;
}
