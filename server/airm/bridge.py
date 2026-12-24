"""Runs only inside the isolated network namespace. No host TCP listener."""

import fcntl
import os
import selectors
import socket
import socketserver
import sys
import threading


class Connect(socketserver.BaseRequestHandler):
    def handle(self):
        with socket.socket(socket.AF_UNIX) as local, selectors.DefaultSelector() as events:
            local.connect("/model.sock")
            incoming = self.request
            events.register(local, selectors.EVENT_READ, incoming)
            events.register(incoming, selectors.EVENT_READ, local)
            while True:
                ready = events.select(timeout=70)
                if not ready:
                    return
                for key, _ in ready:
                    assert isinstance(key.fileobj, socket.socket)
                    data = key.fileobj.recv(65536)
                    if not data:
                        return
                    key.data.sendall(data)


class Bridge(socketserver.TCPServer):
    def handle_error(self, request, client_address):
        pass


def serve(command: list[str]):
    # Both processes stay in the same isolated PID namespace. Closing the
    # parent or the stdio process destroys the namespace including the relay.
    with Bridge(("127.0.0.1", 18453), Connect) as bridge:
        child = os.fork()
        if child == 0:
            bridge.server_close()
            os.execv(command[0], command)
        os.close(0)
        os.close(1)
        threading.Thread(target=bridge.serve_forever, daemon=True).start()
        _, result = os.waitpid(child, 0)
        os._exit(os.waitstatus_to_exitcode(result) & 255)


if __name__ == "__main__":
    # The host waiter and this PID 1 both hold the read lock. Recovery must
    # wait for the namespace to die even if the waiter is killed first.
    lease = os.open("/lease", os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    fcntl.lockf(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
    serve(sys.argv[1:])
