import assert from "node:assert/strict";
import { test } from "node:test";
import {
  AttemptLimiter,
  COOKIE_NAME,
  SESSION_TTL_SECONDS,
  authState,
  isSignedIn,
  passwordMatches,
  readCookie,
  signSession,
  verifySession,
} from "../lib/session.ts";

const SECRET = "s".repeat(40);
const PASSWORD = "correct horse";
const NOW = 1_800_000_000;
const ENV = { DASHBOARD_PASSWORD: PASSWORD, DASHBOARD_SESSION_SECRET: SECRET };

const requestWith = (cookie?: string) =>
  new Request("http://localhost/api/live/dispute/x", { headers: cookie ? { cookie } : {} });

test("sign-in is off with no password, on with a password and a long secret, misconfigured otherwise", () => {
  assert.equal(authState({}), "off");
  assert.equal(authState({ DASHBOARD_PASSWORD: "x" }), "misconfigured");
  assert.equal(authState({ DASHBOARD_PASSWORD: "x", DASHBOARD_SESSION_SECRET: "short" }), "misconfigured");
  assert.equal(authState(ENV), "on");
});

test("a freshly signed session verifies and expires after the TTL", () => {
  const token = signSession(NOW, SECRET, PASSWORD);
  assert.equal(verifySession(token, SECRET, PASSWORD, NOW + 10), true);
  assert.equal(verifySession(token, SECRET, PASSWORD, NOW + SESSION_TTL_SECONDS - 1), true);
  assert.equal(verifySession(token, SECRET, PASSWORD, NOW + SESSION_TTL_SECONDS), false);
});

test("a tampered expiry or signature is rejected", () => {
  const token = signSession(NOW, SECRET, PASSWORD);
  const [expiry, sig] = token.split(".");
  assert.equal(verifySession(`${Number(expiry) + 99999}.${sig}`, SECRET, PASSWORD, NOW), false);
  assert.equal(verifySession(`${expiry}.${sig.slice(0, -2)}AA`, SECRET, PASSWORD, NOW), false);
  assert.equal(verifySession(`${expiry}.`, SECRET, PASSWORD, NOW), false);
  assert.equal(verifySession(`.${sig}`, SECRET, PASSWORD, NOW), false);
  assert.equal(verifySession("garbage", SECRET, PASSWORD, NOW), false);
  assert.equal(verifySession(undefined, SECRET, PASSWORD, NOW), false);
});

test("a session signed with another secret is rejected", () => {
  const token = signSession(NOW, "x".repeat(40), PASSWORD);
  assert.equal(verifySession(token, SECRET, PASSWORD, NOW), false);
});

test("changing the password signs everyone out", () => {
  const token = signSession(NOW, SECRET, PASSWORD);
  assert.equal(verifySession(token, SECRET, "a different password", NOW), false);
});

test("passwordMatches is exact and handles different lengths", () => {
  assert.equal(passwordMatches(PASSWORD, PASSWORD), true);
  assert.equal(passwordMatches("correct horse ", PASSWORD), false);
  assert.equal(passwordMatches("", PASSWORD), false);
  assert.equal(passwordMatches("x".repeat(5000), PASSWORD), false);
});

test("readCookie finds the named cookie among several and ignores lookalikes", () => {
  assert.equal(readCookie(`a=1; ${COOKIE_NAME}=tok.en; b=2`, COOKIE_NAME), "tok.en");
  assert.equal(readCookie(`x${COOKIE_NAME}=nope`, COOKIE_NAME), undefined);
  assert.equal(readCookie(null, COOKIE_NAME), undefined);
});

test("isSignedIn requires a valid cookie, and is false when sign-in is off", () => {
  const good = `${COOKIE_NAME}=${signSession(NOW, SECRET, PASSWORD)}`;
  assert.equal(isSignedIn(requestWith(good), ENV, NOW * 1000), true);
  assert.equal(isSignedIn(requestWith(), ENV, NOW * 1000), false);
  assert.equal(isSignedIn(requestWith(`${COOKIE_NAME}=forged.value`), ENV, NOW * 1000), false);
  assert.equal(isSignedIn(requestWith(good), {}, NOW * 1000), false);
});

test("the limiter allows the limit, then reports a wait, then recovers", () => {
  const lim = new AttemptLimiter(3, 60_000);
  assert.deepEqual([0, 1000, 2000].map((t) => lim.check("ip", t)), [0, 0, 0]);
  assert.equal(lim.check("ip", 10_000), 50);
  assert.equal(lim.check("ip", 60_001), 0);
});

test("the limiter counts each client separately", () => {
  const lim = new AttemptLimiter(1, 60_000);
  assert.equal(lim.check("a", 0), 0);
  assert.ok(lim.check("a", 1) > 0);
  assert.equal(lim.check("b", 1), 0);
});
