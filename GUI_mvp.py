"""Launch the current reader without loading old API integration settings."""

from http.server import ThreadingHTTPServer
import webbrowser
from studio import Local


def main():
    with ThreadingHTTPServer(("127.0.0.1", 8807), Local) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    main()
