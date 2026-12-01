"""Reuse one CA-loaded SSLContext for every `requests` HTTPS connection.

requests >= 2.32.5 dropped its preloaded SSLContext, so each new HTTPS connection makes urllib3
call load_verify_locations(certifi cacert.pem). Under OpenSSL 3.0 that parse costs 0.6-0.7s per
connection, and plugins that open a fresh session per call (rgthree Civitai info, often on the
event loop thread; lora-companion; Manager) pay it every time.

This restores the 2.32.2-2.32.4 behaviour: for verify=True (default certifi bundle, no
REQUESTS_CA_BUNDLE / custom path) the pool gets one shared context loaded once, and cert_verify
stops handing urllib3 the bundle path to reload. verify=False, custom CA paths and adapters that
bring their own ssl_context are left alone, and so are client-cert (mTLS) requests.

Kill switch: create ComfyUI/user/requests_ssl_cache.disable and restart.
"""
import logging
import os

import folder_paths

LOG = "[requests-ssl-cache]"


def _install():
  if os.path.exists(os.path.join(folder_paths.get_user_directory(), "requests_ssl_cache.disable")):
    logging.info("%s skipped: user/requests_ssl_cache.disable exists", LOG)
    return
  import requests
  from requests import adapters
  from requests.utils import extract_zipped_paths
  from urllib3.util.ssl_ import create_urllib3_context

  if getattr(adapters, "_preloaded_ssl_context", None) is not None:
    logging.info("%s skipped: requests %s already preloads its SSLContext", LOG, requests.__version__)
    return
  orig_ctx_fn = getattr(adapters, "_urllib3_request_context", None)
  orig_cert_verify = adapters.HTTPAdapter.cert_verify
  if orig_ctx_fn is None or getattr(orig_ctx_fn, "_slowargo", False):
    if orig_ctx_fn is None:
      logging.warning("%s skipped: requests %s has no _urllib3_request_context", LOG, requests.__version__)
    return

  ctx = create_urllib3_context()
  ctx.load_verify_locations(extract_zipped_paths(adapters.DEFAULT_CA_BUNDLE_PATH))

  def request_context(request, verify, client_cert, poolmanager, *args, **kwargs):
    host_params, pool_kwargs = orig_ctx_fn(request, verify, client_cert, poolmanager, *args, **kwargs)
    # A client cert is loaded into the context urllib3 is given (load_cert_chain), so sharing
    # ctx would present it to every later host: those pools keep requests' per-connection context.
    if (verify is True and client_cert is None and host_params.get("scheme") == "https"
        and not getattr(poolmanager, "connection_pool_kw", {}).get("ssl_context")):
      pool_kwargs["ssl_context"] = ctx
    return host_params, pool_kwargs

  def cert_verify(self, conn, url, verify, cert):
    orig_cert_verify(self, conn, url, verify, cert)
    if verify is True and (getattr(conn, "conn_kw", None) or {}).get("ssl_context") is ctx:
      # The shared context already holds the default bundle; a path here would make urllib3 reparse it.
      conn.ca_certs = None
      conn.ca_cert_dir = None

  request_context._slowargo = True
  adapters._urllib3_request_context = request_context
  adapters.HTTPAdapter.cert_verify = cert_verify
  logging.info("%s installed for requests %s", LOG, requests.__version__)


try:
  _install()
except Exception:
  logging.exception("%s install failed; requests keeps its default behaviour", LOG)
