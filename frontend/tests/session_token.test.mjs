import assert from 'node:assert/strict';
import test from 'node:test';

import {
  SESSION_HEADER,
  getSessionToken,
  rememberSessionToken,
  resetSessionTokenForTests,
  withSessionHeader,
} from '../src/services/sessionToken.ts';

test('session token: absent until issued, then echoed on later requests', () => {
  resetSessionTokenForTests();
  assert.equal(getSessionToken(), null);
  assert.deepEqual(withSessionHeader({ A: '1' }), { A: '1' });
  assert.equal(withSessionHeader(), undefined);

  rememberSessionToken(new Response('{}', { headers: { [SESSION_HEADER]: 'v1.abc.1.sig' } }));
  assert.equal(getSessionToken(), 'v1.abc.1.sig');
  assert.deepEqual(withSessionHeader({ A: '1' }), { A: '1', [SESSION_HEADER]: 'v1.abc.1.sig' });
});

test('session token: responses without the header leave the token untouched, new ones replace it', () => {
  resetSessionTokenForTests();
  rememberSessionToken(new Response('{}', { headers: { [SESSION_HEADER]: 'old' } }));
  rememberSessionToken(new Response('{}'));
  assert.equal(getSessionToken(), 'old');
  rememberSessionToken(new Response('{}', { headers: { [SESSION_HEADER]: 'fresh' } }));
  assert.equal(getSessionToken(), 'fresh');
  resetSessionTokenForTests();
});
