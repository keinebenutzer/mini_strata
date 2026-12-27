import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createAgentTools } from '../server/agent/tools-settings.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const repo = resolve(here, '../../..');
const belt = join(repo, 'belt');
const recipeArgs = [
  'run', '--project', belt,
  'python', join(belt, 'mcp_server.py'),
  '--db', join(belt, 'sql', 'belt.db'),
  '--registry', join(belt, 'sql', 'lookups.yaml'),
  '--config', join(belt, 'belt_config.json'),
];

function make(dir, beltConfigPath, initial = { custom: [] }) {
  let saved = initial;
  const tools = createAgentTools({
    read: () => saved,
    write: value => { saved = value; },
    dataDir: dir,
    beltConfigPath,
  });
  return { tools, saved: () => saved };
}

function cleanup(dir) {
  rmSync(dir, { recursive: true, force: true });
}

test('SQL switch registers exactly one canonical guertel server with absolute recipe paths, then removes it', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-belt-toggle-'));
  try {
    const { tools, saved } = make(dir, join(dir, 'missing-config.json'));
    let view = tools.update({ guertel: { sql: true } });
    tools.update({ guertel: { sql: true } });
    const rows = saved().custom.filter(tool => tool.id === 'guertel');
    assert.equal(rows.length, 1);
    assert.equal(rows[0].kind, 'server');
    assert.equal(rows[0].enabled, true);
    assert.equal(rows[0].address, 'uv');
    assert.deepEqual(rows[0].args, recipeArgs);
    assert.ok(!rows[0].args.includes('--no-mem0'));
    assert.equal(view.guertel.sql, true);
    const server = tools.profileView().servers['custom-guertel'];
    assert.equal(server.command, 'uv');
    assert.deepEqual(server.args, recipeArgs);

    view = tools.update({ guertel: { sql: false } });
    assert.equal(saved().custom.some(tool => tool.id === 'guertel'), false);
    assert.equal(view.guertel.sql, false);
    assert.equal(tools.profileView().servers['custom-guertel'], undefined);
    assert.deepEqual(JSON.parse(readFileSync(tools.filePath, 'utf8')), { instructions: {}, commands: {} });
  } finally {
    cleanup(dir);
  }
});

test('mem0 switch adds and removes --no-mem0 without replacing the SQL registration', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-belt-toggle-'));
  try {
    const config = join(dir, 'belt_config.json');
    writeFileSync(config, JSON.stringify({ mem0: { url: 'https://mem0.example.invalid', user_id: 'test' } }));
    const { tools, saved } = make(dir, config);
    let view = tools.update({ guertel: { sql: true } });
    assert.deepEqual(view.guertel, { sql: true, mem0: true, belt_available: true, mem0_config_error: false });

    view = tools.update({ guertel: { mem0: false } });
    const row = saved().custom.find(tool => tool.id === 'guertel');
    assert.ok(row.args.includes('--no-mem0'));
    assert.equal(row.args.filter(arg => arg === '--no-mem0').length, 1);
    assert.deepEqual(view.guertel, { sql: true, mem0: false, belt_available: true, mem0_config_error: false });

    view = tools.update({ guertel: { mem0: true } });
    assert.ok(!saved().custom.find(tool => tool.id === 'guertel').args.includes('--no-mem0'));
    assert.deepEqual(view.guertel, { sql: true, mem0: true, belt_available: true, mem0_config_error: false });
  } finally {
    cleanup(dir);
  }
});

test('canonical guertel server with --no-mem0 remains replaceable', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-belt-toggle-'));
  try {
    const { tools, saved } = make(dir, join(dir, 'missing-config.json'));
    tools.update({ guertel: { sql: true } });
    tools.update({ guertel: { mem0: false } });
    tools.update({ guertel: { sql: true } });
    const rows = saved().custom.filter(tool => tool.id === 'guertel');
    assert.equal(rows.length, 1);
    assert.deepEqual(rows[0].args, recipeArgs);
  } finally {
    cleanup(dir);
  }
});

test('mem0 is exposed only when the config file contains a mem0 object', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-belt-toggle-'));
  try {
    const config = join(dir, 'belt_config.json');
    const { tools } = make(dir, config);
    tools.update({ guertel: { sql: true } });
    assert.equal(tools.view().guertel.mem0, null, 'missing file hides the mem0 row');

    writeFileSync(config, '{}');
    assert.equal(tools.view().guertel.mem0, null, 'missing mem0 field hides the mem0 row');

    writeFileSync(config, JSON.stringify({ mem0: { url: 'https://mem0.example.invalid', user_id: 'test' } }));
    assert.equal(tools.view().guertel.mem0, true, 'a configured mem0 object exposes the row without a restart');
  } finally {
    cleanup(dir);
  }
});

test('invalid mem0 config exposes an error flag', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-belt-toggle-'));
  try {
    const config = join(dir, 'belt_config.json');
    const { tools } = make(dir, config);
    writeFileSync(config, '{not json');
    let view = tools.view();
    assert.equal(view.guertel.mem0_config_error, true);
    assert.equal(view.guertel.mem0, null);

    writeFileSync(config, JSON.stringify({ mem0: {} }));
    view = tools.view();
    assert.equal(view.guertel.mem0_config_error, true);
    assert.equal(view.guertel.mem0, null);

    writeFileSync(config, JSON.stringify({ mem0: { url: 'https://mem0.example.invalid' } }));
    view = tools.view();
    assert.equal(view.guertel.mem0_config_error, true);
    assert.equal(view.guertel.mem0, null);
  } finally {
    cleanup(dir);
  }
});

test('view exposes belt availability in a source clone', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-belt-toggle-'));
  try {
    const { tools } = make(dir, join(dir, 'missing-config.json'));
    assert.equal(tools.view().guertel.belt_available, true);
  } finally {
    cleanup(dir);
  }
});

test('SQL switch refuses a foreign server guertel entry', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-belt-toggle-'));
  try {
    const initial = {
      custom: [{
        id: 'guertel', name: 'guertel', about: 'Foreign server.', kind: 'server', enabled: true,
        instructions: '', command: '', address: 'python', args: ['other.py'], cwd: '', shell: 'auto', timeoutSec: 120,
      }],
    };
    const { tools, saved } = make(dir, join(dir, 'missing-config.json'), initial);
    assert.throws(() => tools.update({ guertel: { sql: true } }), /That name is taken by another tool/);
    assert.equal(saved().custom[0].address, 'python');
    assert.deepEqual(saved().custom[0].args, ['other.py']);
  } finally {
    cleanup(dir);
  }
});

test('SQL switch refuses a non-server guertel id and preserves that tool', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-belt-toggle-'));
  try {
    const initial = {
      custom: [{
        id: 'guertel',
        name: 'guertel',
        about: 'Keep this instruction tool.',
        kind: 'instructions',
        enabled: true,
        instructions: 'keep me',
      }],
    };
    const { tools, saved } = make(dir, join(dir, 'missing-config.json'), initial);
    assert.throws(() => tools.update({ guertel: { sql: true } }), /Choose a different tool id/);
    assert.throws(() => tools.update({ guertel: { sql: false } }), /Choose a different tool id/);
    assert.equal(saved().custom.length, 1);
    assert.equal(saved().custom[0].kind, 'instructions');
    assert.equal(saved().custom[0].instructions, 'keep me');
  } finally {
    cleanup(dir);
  }
});
