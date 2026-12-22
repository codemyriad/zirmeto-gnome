// SPDX-License-Identifier: GPL-3.0-or-later
// Chrome can show a new manifest while still executing the old worker. Check
// the actual protocol as well as both versions, without reporting peer IDs.
import assert from 'node:assert/strict';

export async function runningCompanion(context, id, expected, poll, peers) {
 const matches = worker => worker.url() === `chrome-extension://${id}/background.js`;
 const worker = context.serviceWorkers().find(matches) ||
  await context.waitForEvent('serviceworker', {predicate: matches, timeout: 15000});
 const runtime = await worker.evaluate(async () => ({
  id: chrome.runtime.id, version: chrome.runtime.getManifest().version,
  installType: (await chrome.management.getSelf()).installType,
  grants: await chrome.permissions.getAll(),
 }));
 assert.equal(runtime.id, id);
 assert.equal(runtime.version, expected);
 assert.equal(runtime.installType, 'development');
 const peer = await poll(async () => {
  const rows = await peers();
  return rows.length === 1 && rows[0].diagnostics?.filesOk === true &&
   rows[0].automaticVerified === true && rows[0];
 }, 'a single live calls-v2 handshake with readable capture files');
 assert.ok(peer.capabilities.includes('calls-v2'));
 assert.equal(peer.diagnostics.extensionVersion, runtime.version);
 assert.equal(peer.diagnostics.installType, runtime.installType);
 assert.deepEqual(peer.busyTabs, [], 'upgrade checks require an idle browser');
 const grants = {permissions: runtime.grants.permissions.sort(), origins: runtime.grants.origins.sort()};
 return {workerVersion: runtime.version, helloVersion: peer.diagnostics.extensionVersion,
  filesOk: peer.diagnostics.filesOk, callsV2: peer.automaticVerified, grants};
}
