# Inline card experiment

The shipping [ChatGPT desktop plugin](../plugins/animation-fix) uses a bundled local player. This separate prototype is excluded from releases and is unnecessary for Studio. See the [local install guide](../INSTALL.md).

## Run and test

Use Python 3.12 and install the pinned MCP SDK in a virtual environment. Run these commands from this directory.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python check.py
.venv/bin/python server.py
```

Use the in-memory test and `node tests/review_card.js` from the repository root to check the simulated card workflow. No public endpoint is needed for these tests.
