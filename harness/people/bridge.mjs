// Application glue; all four upstream TypeScript modules remain unchanged.
import { registerHooks } from 'node:module';

const upstream = new URL('../../vendor/mycontext-distill/', import.meta.url);
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === '@mycontext/kernel') {
      return nextResolve(new URL('packages/kernel/src/errors.ts', upstream).href, context);
    }
    return nextResolve(specifier, context);
  },
});

let text = '';
process.stdin.setEncoding('utf8');
try {
  for await (const chunk of process.stdin) {
    text += chunk;
    if (Buffer.byteLength(text, 'utf8') > 1048576) throw new Error('input_limit');
  }
  const request = JSON.parse(text);
  const guards = await import(new URL('packages/distill/src/guards.ts', upstream).href);
  const merger = await import(new URL('packages/distill/src/reduce/merger.ts', upstream).href);
  const parser = await import(new URL('packages/distill/src/map/llm-map.ts', upstream).href);
  let result;
  switch (request.operation) {
    case 'merge':
      result = merger.mergeFacet(request.existing ?? null, request.candidate);
      break;
    case 'attribution':
      guards.assertHasEvidence(request.candidate);
      result = guards.assertSelfAttributed(request.candidate, new Map(Object.entries(request.authorship)));
      break;
    case 'distillable':
      result = guards.assertDistillable(request.message, request.conversation, request.options ?? {});
      break;
    case 'parse':
      result = parser.parseFacetItems(request.text, request.facet, request.messages, request.scope, request.workItems ?? []);
      break;
    default:
      throw new Error('unsupported_operation');
  }
  process.stdout.write(JSON.stringify({ ok: true, result }));
} catch (error) {
  // No arbitrary exception/context/stack: upstream errors may contain private text.
  const allowed = new Set(['DISTILL_NO_EVIDENCE', 'PARSE_FAILED', 'CONFIG_INVALID']);
  const code = allowed.has(error?.code) ? error.code : 'BRIDGE_INVALID_INPUT';
  process.stdout.write(JSON.stringify({ ok: false, code }));
  process.exitCode = 1;
}
