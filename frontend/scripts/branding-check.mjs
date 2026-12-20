/** Verify UnitHOS PMS branding on auth/password screens and core locales. */
import assert from "node:assert/strict"
import fs from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..")
const read = (rel) => fs.readFileSync(path.join(root, rel), "utf8")

const updatePwd = read("src/screens/UpdatePassword.tsx")
assert.ok(
  updatePwd.includes('asset("unithos-pms-full.png")'),
  "UpdatePassword.tsx must render unithos-pms-full.png"
)
assert.ok(
  updatePwd.includes('alt="UnitHOS PMS"'),
  'UpdatePassword.tsx must use alt="UnitHOS PMS"'
)
assert.equal(
  updatePwd.includes("kamra-mark.svg"),
  false,
  "UpdatePassword.tsx must not reference kamra-mark.svg"
)
assert.equal(
  updatePwd.includes('alt="Kamra"'),
  false,
  'UpdatePassword.tsx must not use alt="Kamra"'
)
assert.equal(
  /kamra\s*<span[^>]*>\s*PMS/i.test(updatePwd),
  false,
  "UpdatePassword.tsx must not render legacy kamra PMS wordmark"
)

const login = read("src/screens/Login.tsx")
assert.ok(
  login.includes('asset("unithos-pms-full.png")'),
  "Login.tsx must render unithos-pms-full.png"
)
assert.ok(login.includes("UnitHOS PMS"), "Login.tsx must reference UnitHOS PMS")
assert.equal(
  login.includes("kamra-mark.svg"),
  false,
  "Login.tsx must not reference kamra-mark.svg"
)
assert.equal(
  login.includes("Kamra account"),
  false,
  "Login.tsx must not reference Kamra account"
)

const resetKey =
  "Enter the email or username for your UnitHOS PMS account. If it is registered, we will send a reset link."
for (const locale of ["pt", "es"]) {
  const dict = JSON.parse(read(`src/i18n/locales/${locale}.json`))
  assert.ok(
    Object.prototype.hasOwnProperty.call(dict, resetKey),
    `${locale}.json must contain UnitHOS PMS reset-password key`
  )
  assert.ok(
    dict[resetKey].includes("UnitHOS PMS"),
    `${locale}.json reset-password text must reference UnitHOS PMS`
  )
  assert.equal(
    /kamra/i.test(dict[resetKey]),
    false,
    `${locale}.json reset-password text must not reference Kamra`
  )
}

console.log("UnitHOS PMS branding checks passed")
