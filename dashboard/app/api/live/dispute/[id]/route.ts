import { NextResponse } from "next/server";
import { forwardPost, isSafeId } from "@/lib/liveApiProxy";

export const maxDuration = 60;

export async function POST(request: Request, { params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  if (!isSafeId(id)) {
    return NextResponse.json({ error: "invalid id" }, { status: 400 });
  }
  return forwardPost(`/dispute/${encodeURIComponent(id)}`, request);
}
