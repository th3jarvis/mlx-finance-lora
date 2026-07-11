# Security Policy

## Reporting a vulnerability

Please do not report security vulnerabilities through public GitHub issues.

Instead, use GitHub's private [security advisory](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
feature ("Report a vulnerability" under the Security tab), or contact the
maintainers privately.

Please include:

- a description of the issue and its impact,
- steps to reproduce,
- any suggested remediation.

We aim to acknowledge reports within a few working days.

## Scope

This is a local training and evaluation tool. It runs models from your local
Hugging Face cache and generates data on-device. It does not run a network
service. The most relevant concerns are dependency vulnerabilities and the
handling of any credentials used for optional Hugging Face access; never commit
tokens or the generated `mac-ca-bundle.pem`.
