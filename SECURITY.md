# Security

## Threat model

Plaque Reviewer is a single-user application that runs on your own computer.
By default the server listens on 127.0.0.1 only, accepts only local host names
and refuses write requests that come from other web sites. It is not designed
to be exposed to the internet or to untrusted users.

Network mode (`tools/serve_lan.py`) makes the app reachable from other devices
on the local network. It requires a fresh random access token on every start,
but the connection is plain HTTP and is not encrypted. Use it only on a network
you trust.

## Reporting a vulnerability

Please report security problems privately through GitHub's private
vulnerability reporting: open the repository's **Security** tab and choose
**Report a vulnerability**. Do not open a public issue for a security problem.
