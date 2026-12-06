import { useEffect, useState } from "react";

export async function api<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch("/api/" + path, {
    signal,
    method: body === undefined ? "GET" : "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    if (response.status >= 500 && typeof err.detail !== "string") {
      throw new Error("Store API unavailable. Start the backend and refresh.");
    }
    throw new Error(
      typeof err.detail === "string"
        ? err.detail
        : "Request failed (" +
            response.status +
            "). Check your inputs or retry.",
    );
  }
  return response.json();
}

export function useData<T>(path: string, revision = 0) {
  const [data, setData] = useState<T>();
  const [error, setError] = useState("");
  useEffect(() => {
    const ctl = new AbortController();
    setData(undefined);
    setError("");
    api<T>(path, undefined, ctl.signal)
      .then((v) => {
        if (!ctl.signal.aborted) setData(v);
      })
      .catch((e) => {
        if (!ctl.signal.aborted) setError(String(e.message));
      });
    return () => ctl.abort();
  }, [path, revision]);
  return { data, error };
}

export type Product = {
  product_id: string;
  name: string;
  category: string;
  product_type: string;
  price: number;
  cost: number;
  quantity: number;
  available: number;
  brand: string;
  dietary_tags?: string[];
  shelf_life_days?: number;
  reorder_point?: number;
};

export type Health = {
  status: string;
  environment: string;
  store: string;
  simulation_hour: number;
};

export type AssistantStatus = {
  enabled: boolean;
  configured: boolean;
  model: string;
  model_available: boolean;
  reason: string | null;
};

export const money = (n: number | null | undefined) => {
  const val = Number.isFinite(Number(n)) ? Number(n) : 0;
  const formatted = Math.abs(val).toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  return val < 0 ? "-$" + formatted : "$" + formatted;
};

export const signedMoney = (n: number | null | undefined) => {
  const val = Number.isFinite(Number(n)) ? Number(n) : 0;
  if (val > 0) return "+" + money(val);
  return money(val);
};

export const moneyPlain = (n: number | null | undefined) => {
  const val = Number.isFinite(Number(n)) ? Number(n) : 0;
  return val.toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
};

export const pct = (n: number | null | undefined) => {
  const val = Number.isFinite(Number(n)) ? Number(n) : 0;
  return (100 * val).toFixed(1) + "%";
};

export const signedPp = (n: number | null | undefined) => {
  const val = (Number.isFinite(Number(n)) ? Number(n) : 0) * 100;
  const sign = val > 0 ? "+" : "";
  return `${sign}${val.toFixed(2)} pp`;
};
