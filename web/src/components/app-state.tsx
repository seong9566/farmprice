"use client";

import { createContext, use, useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Answer } from "@/lib/ask/answer";
import type { Ask } from "@/lib/ask/types";
import { isScope, restoreInput, START_INPUTS, type Inputs, type Scope } from "@/lib/farm-inputs";
import { clearKept, mergeOnLogin, readKept, writeKept, type Kept } from "@/lib/keep";
import { getSupabase, loginEnabled } from "@/lib/supabase";

export type Account =
  { status: "disabled" | "loading" | "signedOut" } | { status: "signedIn"; userId: string; name: string };
export type SavedResult = { id: number; title: string; head: string };
export type Talk = { id: number; question: string; ask: Ask; answer: Answer };

type State = {
  inputs: Inputs;
  setInput: <S extends Scope>(scope: S, update: (old: Inputs[S]) => Inputs[S]) => void;
  account: Account;
  loginError: string;
  signIn: (scope?: Scope) => Promise<void>;
  signOut: () => Promise<void>;
  /** 회원 탈퇴. 계정과 저장한 정보를 모두 지운다. */
  deleteAccount: () => Promise<boolean>;
  /** 데이터베이스에 저장해 둔 화면들 */
  stored: Set<Scope>;
  saveFarm: (scope: Scope) => Promise<boolean>;
  deleteFarm: (scope: Scope) => Promise<boolean>;
  results: SavedResult[];
  addResult: (title: string, head: string) => void;
  removeResult: (id: number) => void;
  /** 시세 상담. 새것이 앞이고, 화면을 새로 고치면 사라진다. */
  talks: Talk[];
  addTalk: (talk: Omit<Talk, "id">) => void;
  clearTalks: () => void;
};

const Context = createContext<State | null>(null);
export function useAppState() {
  const state = use(Context);
  if (!state) throw new Error("AppState 안에서만 쓸 수 있어요");
  return state;
}

const RESULTS_KEY = "farmprice.results";
/** 로그인하러 카카오에 다녀오는 동안 적던 값을 잠시 맡아 둔다. */
const DRAFT_KEY = "farmprice.draft";
const LOGIN_FAILED = "로그인하지 못했어요. 잠시 뒤 다시 해 주세요.";

function readStorage(storage: Storage, key: string): unknown {
  try {
    return JSON.parse(storage.getItem(key) ?? "null");
  } catch {
    return null;
  }
}
function writeStorage(storage: Storage, key: string, value: unknown) {
  try {
    storage.setItem(key, JSON.stringify(value));
  } catch {
    // 저장 공간을 막아 둔 브라우저에서는 이번 화면에서만 보인다.
  }
}

function readResults(): SavedResult[] {
  const saved = readStorage(localStorage, RESULTS_KEY);
  if (!Array.isArray(saved)) return [];
  return saved
    .filter((r) => typeof r?.id === "number" && typeof r.title === "string" && typeof r.head === "string")
    .slice(0, 5);
}

/** 카카오나 Supabase가 돌려보낸 실패 표시를 읽고 주소에서 지운다. */
function takeLoginError() {
  const url = new URL(window.location.href);
  const hash = new URLSearchParams(url.hash.slice(1));
  if (!url.searchParams.has("error") && !hash.has("error")) return false;
  window.history.replaceState(window.history.state, "", url.pathname);
  return true;
}

export function AppState({ children }: { children: React.ReactNode }) {
  const [inputs, setInputs] = useState<Inputs>(START_INPUTS);
  const [account, setAccount] = useState<Account>({ status: loginEnabled ? "loading" : "disabled" });
  const [loginError, setLoginError] = useState("");
  const [stored, setStored] = useState<Set<Scope>>(new Set());
  const [results, setResults] = useState<SavedResult[]>([]);
  const [talks, setTalks] = useState<Talk[]>([]);
  const userId = account.status === "signedIn" ? account.userId : null;
  const latestInputs = useRef(inputs);
  const kept = useRef<Kept>({ user: null, inputs: {} });
  useEffect(() => {
    latestInputs.current = inputs;
  }, [inputs]);

  const keep = useCallback((next: Kept) => {
    kept.current = next;
    writeKept(next);
  }, []);
  const setInput = useCallback<State["setInput"]>(
    (scope, update) => {
      const next = { ...latestInputs.current, [scope]: update(latestInputs.current[scope]) };
      latestInputs.current = next;
      setInputs(next);
      keep({ ...kept.current, inputs: { ...kept.current.inputs, [scope]: next[scope] } });
    },
    [keep],
  );

  // 브라우저에만 있는 값이라 첫 화면을 그린 뒤에 읽는다.
  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setResults(readResults());
    const saved = readKept();
    // 로그인한 사람이 적던 값은 같은 사람인지 확인한 뒤에 보여 준다.
    kept.current = saved;
    if (saved.user !== null && loginEnabled) return;
    setInputs((old) => ({ ...old, ...saved.inputs }) as Inputs);
  }, []);

  useEffect(() => {
    if (!loginEnabled) return;
    let stop = () => {};
    let cancelled = false;
    const failed = takeLoginError();
    getSupabase()
      .then((supabase) => {
        if (failed) setLoginError(LOGIN_FAILED);
        if (cancelled) return;
        const { data } = supabase.auth.onAuthStateChange((_event, session) => {
          const user = session?.user;
          if (!user && kept.current.user !== null) keep({ user: null, inputs: {} });
          setAccount((old) => {
            if (!user) return { status: "signedOut" };
            if (old.status === "signedIn" && old.userId === user.id) return old;
            const name = user.user_metadata.name ?? user.user_metadata.preferred_username;
            return { status: "signedIn", userId: user.id, name: typeof name === "string" && name ? name : "회원" };
          });
        });
        stop = () => data.subscription.unsubscribe();
      })
      .catch(() => {
        if (cancelled) return;
        setAccount({ status: "signedOut" });
        setLoginError(LOGIN_FAILED);
      });
    return () => {
      cancelled = true;
      stop();
    };
  }, [keep]);

  // 로그인하면 저장해 둔 농장 정보를 불러온다.
  useEffect(() => {
    if (!userId) return;
    let cancelled = false;
    (async () => {
      const supabase = await getSupabase();
      const { data, error } = await supabase.from("farm_profiles").select("scope, inputs");
      if (cancelled) return;
      if (error) {
        setLoginError("저장한 농장 정보를 불러오지 못했어요. 화면을 새로 고쳐 주세요.");
        return;
      }
      const found: Partial<Record<Scope, unknown>> = {};
      for (const row of data) if (isScope(row.scope)) found[row.scope] = row.inputs;
      setStored(new Set(Object.keys(found) as Scope[]));
      const draft = readStorage(sessionStorage, DRAFT_KEY) as { scope?: unknown; input?: unknown } | null;
      sessionStorage.removeItem(DRAFT_KEY);
      const merged = mergeOnLogin(readKept(), userId, found);
      Object.assign(found, merged.shown);
      if (draft && isScope(draft.scope)) {
        const input = restoreInput(draft.scope, draft.input);
        if (input) found[draft.scope] = merged.kept.inputs[draft.scope] = input;
      }
      keep(merged.kept);
      setInputs((old) => {
        const next: Record<string, unknown> = { ...old };
        for (const [scope, saved] of Object.entries(found))
          next[scope] = restoreInput(scope as Scope, saved) ?? old[scope as Scope];
        return next as Inputs;
      });
    })();
    return () => {
      cancelled = true;
    };
  }, [userId, keep]);

  const signIn = useCallback(async (scope?: Scope) => {
    setLoginError("");
    if (scope) writeStorage(sessionStorage, DRAFT_KEY, { scope, input: latestInputs.current[scope] });
    const supabase = await getSupabase();
    const { error } = await supabase.auth.signInWithOAuth({
      provider: "kakao",
      options: { redirectTo: window.location.origin + window.location.pathname },
    });
    if (error) setLoginError(LOGIN_FAILED);
  }, []);

  /** 이 기기에서만 로그아웃하고, 같은 컴퓨터를 쓰는 다음 사람에게 농장 정보가 남지 않게 지운다. */
  const signOut = useCallback(async () => {
    const supabase = await getSupabase();
    await supabase.auth.signOut({ scope: "local" });
    setInputs(START_INPUTS);
    kept.current = { user: null, inputs: {} };
    clearKept();
    setStored(new Set());
    setResults([]);
    setTalks([]);
    writeStorage(localStorage, RESULTS_KEY, []);
  }, []);

  const deleteAccount = useCallback(async () => {
    const supabase = await getSupabase();
    const { error } = await supabase.rpc("delete_my_account");
    if (error) return false;
    // 계정은 이미 지워졌으니, 뒷정리가 실패해도 탈퇴는 끝난 것이다.
    await signOut().catch(() => {});
    return true;
  }, [signOut]);

  const saveFarm = useCallback(
    async (scope: Scope) => {
      const supabase = await getSupabase();
      const { error } = await supabase
        .from("farm_profiles")
        .upsert({ scope, inputs: latestInputs.current[scope] }, { onConflict: "user_id,scope" });
      if (error) return false;
      setStored((old) => new Set(old).add(scope));
      const unsaved = { ...kept.current.inputs };
      delete unsaved[scope];
      keep({ ...kept.current, inputs: unsaved });
      return true;
    },
    [keep],
  );

  const deleteFarm = useCallback(async (scope: Scope) => {
    const supabase = await getSupabase();
    const { error } = await supabase.from("farm_profiles").delete().eq("scope", scope);
    if (!error) setStored((old) => new Set([...old].filter((s) => s !== scope)));
    return !error;
  }, []);

  const changeResults = useCallback((change: (old: SavedResult[]) => SavedResult[]) => {
    const next = change(readResults());
    writeStorage(localStorage, RESULTS_KEY, next);
    setResults(next);
  }, []);
  const addResult = useCallback(
    (title: string, head: string) => changeResults((old) => [{ id: Date.now(), title, head }, ...old].slice(0, 5)),
    [changeResults],
  );
  const removeResult = useCallback(
    (id: number) => changeResults((old) => old.filter((r) => r.id !== id)),
    [changeResults],
  );

  const addTalk = useCallback<State["addTalk"]>(
    (talk) => setTalks((old) => [{ ...talk, id: (old[0]?.id ?? 0) + 1 }, ...old].slice(0, 5)),
    [],
  );
  const clearTalks = useCallback(() => setTalks([]), []);

  const value = useMemo<State>(
    () => ({
      inputs,
      setInput,
      account,
      loginError,
      signIn,
      signOut,
      deleteAccount,
      stored,
      saveFarm,
      deleteFarm,
      results,
      addResult,
      removeResult,
      talks,
      addTalk,
      clearTalks,
    }),
    [
      inputs,
      setInput,
      account,
      loginError,
      signIn,
      signOut,
      deleteAccount,
      stored,
      saveFarm,
      deleteFarm,
      results,
      addResult,
      removeResult,
      talks,
      addTalk,
      clearTalks,
    ],
  );
  return <Context value={value}>{children}</Context>;
}
