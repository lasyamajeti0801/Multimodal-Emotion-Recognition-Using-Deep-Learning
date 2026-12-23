import type { EmotionLabel } from "../types/emotion";

export interface EmotionMetadata {
  valence: "positive" | "negative" | "neutral" | "mixed";
  cueSummary: string;
}

export const EMOTION_METADATA: Record<EmotionLabel, EmotionMetadata> = {
  angry: {
    valence: "negative",
    cueSummary: "Furrowed brows, tense vocal pitch/energy, assertive or hostile phrasing.",
  },
  disgust: {
    valence: "negative",
    cueSummary: "Nose wrinkle / upper-lip raise, low spectral tilt, aversion lexicon.",
  },
  fear: {
    valence: "negative",
    cueSummary: "Raised upper eyelids, elevated vocal tremor, threat or anxiety cues.",
  },
  happy: {
    valence: "positive",
    cueSummary: "Duchenne smile / cheek raise, buoyant pitch contour, positive affect words.",
  },
  neutral: {
    valence: "neutral",
    cueSummary: "Relaxed facial muscles, steady fundamental frequency, matter-of-fact text.",
  },
  sad: {
    valence: "negative",
    cueSummary: "Downturned lip corners, lower RMS energy/speaking rate, loss phrasing.",
  },
  surprise: {
    valence: "mixed",
    cueSummary: "Widened eyes & mouth opening, sharp F0 rise, exclamation emphasis.",
  },
};
