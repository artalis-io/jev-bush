# jb-serve

Copied from inkleberry 23eecb5 apps/serve/README.md; shared-component candidate.

The composition root of the optional HTTP server: one provider worker thread,
the OpenJev HTTP coordinator and the Keel transport. It is the only place that
chooses concrete backends, reads the environment, loads credentials, writes
logs and talks to systemd. See [the serving guide](../../docs/serving.md).

```sh
make jb-serve
JB_TOKENIZER_SHA256=... JB_WEIGHTS_SHA256=...,... ./jb-serve /path/to/model 8080
./jb-serve --serve          # packaged service: every setting from JB_SERVE_*
./jb-serve --check-config   # validate the service environment and exit
```
