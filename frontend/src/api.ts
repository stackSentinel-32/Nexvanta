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
  available: number;
  brand: string;
};
export type Health = {
  status: string;
  environment: string;
  store: string;
  simulation_hour: number;
};
export const money = (n: number) =>
  n.toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
export const pct = (n: number) => (100 * n).toFixed(1) + "%";
