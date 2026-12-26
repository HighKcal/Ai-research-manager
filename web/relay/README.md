# AIRM 개인용 중계

PC와 등록 앱이 모두 외향 WSS로 접속한다. 웹 배포 호스트와 별도로 운영하며 `/v2/<release>`에서 WebSocket 요청만 받는다. 새 방 생성, 임의 URL 전달, 오프라인 메시지 적재와 본문 로깅은 없다. 이 모듈은 업무 API와 Noise 키를 갖지 않는다.

```sh
# 저장소 루트. 상위 web의 npm ci는 기존 설치 절차에 있다.
(cd web/relay && npm ci --no-fund --no-audit && npm run typecheck && npm test)
(cd web && npx --no-install prettier --check relay/src relay/tests)
```

Miniflare 5와 로컬 workerd에서 SQLite 기반 `PersonalRoom` 하나를 사용한다. 시험은 루프백과 임시 자체 서명 인증서에 한정하며 `openssl`이 필요하다. 배포나 로그인은 실행하지 않는다. [WebSocket 절전](https://developers.cloudflare.com/durable-objects/best-practices/websockets/)을 위해 소켓 부속 정보로만 연결 짝을 복구한다. 대기 만료에는 가장 이른 10초 기한으로 알람 한 개를 예약한다.

- PC에는 32바이트 난수 자격, Worker에는 그 base64url 문자열의 SHA-256 검증값만 둔다. PC 자격 교체 시 배포 세대도 교체한다. 브라우저는 정확한 HTTPS 출처와 첫 메시지의 연결 별칭을 사용한다.
- 연결 대기는 최대 두 개, 활성 앱 하나, PC당 일분에 앱 결합 12회다. 각 소켓의 분당 프레임은 900개, 발신량은 PC 16 MiB, 앱 8 MiB 이하다. 텍스트는 제어용으로 제한하고 바이너리는 16바이트 연결 ID까지 총 32 KiB다. 초과 시 연결을 닫는다. 이 제한은 사업자 계정 전체의 무료 한도를 보장하지 않는다.
- PC 교체 시 이전 세대 전부를 닫는다. 모바일 교체·철회 시 해당 연결만 해제한다. [종료 프레임](https://developers.cloudflare.com/workers/runtime-apis/websockets/)을 받은 시각과 소켓 종료 완료는 다를 수 있다. 어느 쪽도 업무 처리 여부를 뜻하지 않는다.
