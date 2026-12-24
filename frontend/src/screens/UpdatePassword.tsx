/* Set a new password from a reset-email key (?key=), or change the current
   user's password when already signed in. Uses Frappe's update_password. */

import { useEffect, useMemo, useState, type ReactNode } from "react"
import { Link, useNavigate, useSearchParams } from "react-router-dom"
import { serverError, signInOptions, updatePassword } from "../lib/api"
import { asset } from "../lib/asset"
import { useAuth } from "../lib/auth"
import { useT, t as translate } from "../lib/i18n"
import { Button } from "../components/ui/button"

const inputCls =
  "w-full rounded border border-[#1e293b] bg-[#0d1522] px-3 py-2 text-sm " +
  "text-[#f8fafc] placeholder:text-[#64748b] " +
  "focus:outline-2 focus:outline-offset-1 focus:outline-[#1ea6da]"

export default function UpdatePassword() {
  const { t } = useT()
  const { status, refresh } = useAuth()
  const navigate = useNavigate()
  const [params] = useSearchParams()
  const key = (params.get("key") || "").trim()
  const expired = params.get("password_expired") === "true"
  const byKey = Boolean(key)

  const [oldPwd, setOldPwd] = useState("")
  const [pwd, setPwd] = useState("")
  const [confirm, setConfirm] = useState("")
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [done, setDone] = useState(false)
  const [passwords, setPasswords] = useState(true)

  useEffect(() => {
    signInOptions().then((o) => setPasswords(o.password_login))
  }, [])

  const mismatch = useMemo(
    () => Boolean(confirm) && pwd !== confirm,
    [pwd, confirm],
  )

  if (!passwords) {
    return (
      <Shell>
        <p className="text-sm text-[#3f4941]">
          {t("Password sign-in is turned off on this site.")}
        </p>
        <Link
          to="/login"
          className="mt-4 inline-block text-sm font-medium text-[#1E7B4F] hover:underline"
        >
          {t("Back to sign in")}
        </Link>
      </Shell>
    )
  }

  // signed-out with no key: send them to forgot-password on login
  if (!byKey && status === "anon") {
    return (
      <Shell>
        <p className="text-sm text-zinc-300">
          {t("To reset your password, ask for a link from the sign-in screen.")}
        </p>
        <Link
          to="/login"
          className="mt-4 inline-block text-sm font-medium text-[#1ea6da] hover:underline"
        >
          {t("Back to sign in")}
        </Link>
      </Shell>
    )
  }

  if (status === "loading" && !byKey) {
    return (
      <Shell>
        <p className="text-sm text-zinc-400">{t("Loading…")}</p>
      </Shell>
    )
  }

  async function submit() {
    if (mismatch || !pwd) return
    setBusy(true)
    setError(null)
    try {
      await updatePassword({
        new_password: pwd,
        key: byKey ? key : undefined,
        old_password: byKey ? undefined : oldPwd,
      })
      setDone(true)
      await refresh()
      if (import.meta.env.PROD) {
        window.location.assign("/kamra/")
      } else {
        navigate("/", { replace: true })
      }
    } catch (e) {
      setError(serverError(e))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Shell>
      <h1 className="mb-1 text-lg font-semibold text-white">
        {expired
          ? t("Your password has expired")
          : byKey
            ? t("Choose a new password")
            : t("Change password")}
      </h1>
      <p className="mb-4 text-sm text-zinc-400">
        {byKey
          ? t("Pick a password you have not used on this hotel before.")
          : t("Enter your current password, then the new one twice.")}
      </p>

      <form
        className="space-y-3"
        onSubmit={(e) => {
          e.preventDefault()
          submit()
        }}
      >
        {!byKey && (
          <label className="block">
            <span className="mb-1 block text-xs font-medium text-zinc-300">
              {t("Current password")}
            </span>
            <input
              className={inputCls}
              type="password"
              autoComplete="current-password"
              value={oldPwd}
              onChange={(e) => setOldPwd(e.target.value)}
              required
            />
          </label>
        )}
        <label className="block">
          <span className="mb-1 block text-xs font-medium text-zinc-300">
            {t("New password")}
          </span>
          <input
            className={inputCls}
            type="password"
            autoComplete="new-password"
            value={pwd}
            onChange={(e) => setPwd(e.target.value)}
            required
          />
        </label>
        <label className="block">
          <span className="mb-1 block text-xs font-medium text-zinc-300">
            {t("Confirm new password")}
          </span>
          <input
            className={inputCls}
            type="password"
            autoComplete="new-password"
            value={confirm}
            onChange={(e) => setConfirm(e.target.value)}
            required
          />
        </label>

        {mismatch && (
          <p className="text-sm text-red-400">{t("The new passwords do not match.")}</p>
        )}
        {error && (
          <div className="rounded border border-red-500/30 bg-red-950/40 px-3 py-2 text-sm text-red-200">
            {translate(error)}
          </div>
        )}
        {done && (
          <p className="text-sm text-emerald-400">{t("Password updated. Signing you in…")}</p>
        )}

        <Button
          className="w-full justify-center rounded bg-[#1ea6da] py-2 text-white hover:bg-[#1789b8] focus-visible:outline-[#1ea6da]"
          disabled={
            busy ||
            mismatch ||
            !pwd ||
            !confirm ||
            (!byKey && !oldPwd)
          }
          type="submit"
        >
          {busy ? t("Saving…") : t("Save password")}
        </Button>
      </form>

      {!byKey && (
        <Link
          to="/"
          className="mt-4 inline-block text-sm text-zinc-400 hover:text-[#1ea6da]"
        >
          {t("Cancel")}
        </Link>
      )}
    </Shell>
  )
}

function Shell(props: { children: ReactNode }) {
  return (
    <div className="flex min-h-[100dvh] flex-col items-center justify-center bg-[#06080c] px-4">
      <div
        className="fixed inset-x-0 top-0 h-[3px] bg-gradient-to-r from-[#1ea6da] to-[#736cf0]"
        aria-hidden
      />
      <div className="w-full max-w-sm">
        <div className="mb-6 flex flex-col items-center gap-3">
          <img
            src={asset("unithos-pms-full.png")}
            alt="UnitHOS PMS"
            className="h-20 w-auto object-contain"
          />
        </div>
        <div className="rounded-xl border border-[#1e293b] bg-[#0d1522] p-6 shadow-xl">
          {props.children}
        </div>
      </div>
    </div>
  )
}
