# MyContext distillation modules

Original source: <https://github.com/openTrinity/mycontext>, revision `23c6f609fb1d392f922e19dae7bee174075a2569`.

The four source files listed in `upstream.json` are copied **without modification**. They are licensed under **Elastic License 2.0**, not under any broader repository licence. The original [LICENSE](LICENSE) and copyright notices are retained. The licence includes restrictions on hosted/managed services; check the intended use before distributing this functionality as a service.

SuperEmployee's adapter is in `harness/people/`. Its Node module resolver maps `@mycontext/kernel` to the original copied `errors.ts`; type-only workspace imports are erased by Node's TypeScript support. This avoids installing or modifying the upstream desktop application. Node.js 22.15+ with `registerHooks` and TypeScript stripping is required; tested locally with Node.js 24.22.1.

This stage reuses evidence parsing, attribution guards and the pure merge function. It does not run upstream channels, connect real messages, infer organisational authority, or enable automatic knowledge publication. The Python host adds explicit scope and missing-attribution checks and prevents confidence inflation on a replay of the same evidence; original merge behaviour remains directly testable.
