# Pi Sysadmin | Agent prototype

An early experiment in model-assisted infrastructure administration from a Raspberry Pi. The checked-in Python module shows an agent loop with separate configuration, infrastructure client, and tool execution interfaces. Those supporting modules are not included here; this repository is not a standalone installer.

## Architecture and review boundaries

Model proposes a tool request → application evaluates the request → a separate executor handles approved operations. Treat the code as a prototype, not a verified security boundary. Do not connect it to production systems.

A public follow-on should use a mock backend and synthetic data, default to read-only, enforce authorization outside the model, and test that unauthorized requests are denied. Keep keys, addresses, hostnames, and logs with real data out of examples and release artifacts.
