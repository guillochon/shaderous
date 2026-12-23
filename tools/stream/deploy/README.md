# The relay on a server (stream.astrocrash.net)

The relay (`tools/stream/relay.mjs`) runs behind nginx, which holds the TLS certificate.

- **Files:** `/opt/shaderous-relay`, with `package.json` set to `{"type": "module"}`. It holds the relay and the modules it imports, at their paths in the repository:
  - `tools/stream/relay.mjs`, `tools/stream/store.mjs` and `tools/stream/ws.mjs`
  - `src/stream/wire.js`
  - `src/stream/regions.js`
- **Tokens:** `/etc/shaderous-relay.env`, mode 600, owned by root. It sets:
  - `SHADEROUS_RELAY_JOB_TOKEN`, which a job sends.
  - `SHADEROUS_RELAY_VIEW_TOKEN`, which a viewer sends as `?key=`. If it is empty, anyone may watch.
  - Optionally `SHADEROUS_RELAY_FRAME_MB`, the most a frame may take unpacked (100 if unset). The relay asks the job for no finer a level than fits, and refuses a frame past 1.5 times it. It holds up to about seven times a frame at its peak (590 MB for frames of 80 MB to one viewer), so keep this under a tenth of the memory cap.
- **Service:** `shaderous-relay.service`, installed in `/etc/systemd/system/`.
  - The relay listens on 127.0.0.1:8722, as a dynamic user that can write nothing.
  - Memory is capped at 1 GB.
- **nginx:** `nginx-stream.astrocrash.net.conf`, installed as `/etc/nginx/sites-enabled/18-shaderous-relay`.
  - TLS comes from Let's Encrypt (`certbot certonly --webroot -w /var/www/html`, with `renew_hook = systemctl reload nginx`).
  - The proxy does not buffer, so the server-sent events (`/events`) go through, and `/runs/NAME/socket` is upgraded to a WebSocket.
  - The read timeout is 1 h.
  - Uploads can be up to 512 MB.
  - There is no gzip, because frames arrive gzipped.

Update the relay after a change:

    scp tools/stream/relay.mjs tools/stream/store.mjs tools/stream/ws.mjs astrocrash.net:/opt/shaderous-relay/tools/stream/
    scp src/stream/wire.js src/stream/regions.js astrocrash.net:/opt/shaderous-relay/src/stream/
    ssh astrocrash.net 'systemctl restart shaderous-relay'

Restarting drops the runs it holds. A running job sends its header again after one refused frame (409). A page following over the socket goes on with events, which reconnect on their own.

Stream a run, with the tokens read from the server:

    export SHADEROUS_STREAM_TOKEN=$(ssh astrocrash.net 'sed -n s/^SHADEROUS_RELAY_JOB_TOKEN=//p /etc/shaderous-relay.env')
    node tools/headless/cli.mjs run --problem kelvin-helmholtz --dim 2 --n 512 --stream https://stream.astrocrash.net/runs/NAME

To follow it, a page uses `https://stream.astrocrash.net/runs/NAME?key=VIEW_TOKEN`.
