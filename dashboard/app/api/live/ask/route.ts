import { forwardPost } from "@/lib/liveApiProxy";

export const maxDuration = 60;

export async function POST(request: Request) {
  return forwardPost("/ask", request);
}
