import { useCallback, useEffect, useRef, useState } from "react";
import {
  argmax,
  drawFromBag,
  isHit,
  pointsFor,
  RECOGNITION_THRESHOLD,
  ROUND_MS,
  STABLE_HITS,
} from "../lib/game";
import type { Prediction } from "../lib/labels";

export interface GameView {
  active: boolean;
  phase: "draw" | "success" | "fail";
  target: number;
  score: number;
  best: number;
  streak: number;
  msLeft: number;
  gained: number;
  guess: number | null;
  round: number;
  skip: () => void;
}

const ARM_MS = 450;

export function useGame(options: {
  enabled: boolean;
  classCount: number;
  prediction: Prediction | null;
  onRoundStart: () => void;
}): GameView {
  const { enabled, classCount, prediction, onRoundStart } = options;
  const [phase, setPhase] = useState<"draw" | "success" | "fail">("draw");
  const [target, setTarget] = useState(0);
  const [score, setScore] = useState(0);
  const [best, setBest] = useState(0);
  const [streak, setStreak] = useState(0);
  const [msLeft, setMsLeft] = useState(ROUND_MS);
  const [gained, setGained] = useState(0);
  const [guess, setGuess] = useState<number | null>(null);
  const [round, setRound] = useState(0);

  const bagRef = useRef<number[]>([]);
  const targetRef = useRef(0);
  const predictionRef = useRef<Prediction | null>(prediction);
  const scoreRef = useRef(0);
  const previousRef = useRef<number | null>(null);
  const lastStartRef = useRef(0);
  const onRoundStartRef = useRef(onRoundStart);
  predictionRef.current = prediction;
  scoreRef.current = score;
  onRoundStartRef.current = onRoundStart;
  targetRef.current = target;

  const startRound = useCallback(() => {
    if (classCount <= 0) return;
    const now = performance.now();
    if (now - lastStartRef.current < 50) return;
    lastStartRef.current = now;
    const dealt = drawFromBag(bagRef.current, classCount, previousRef.current);
    bagRef.current = dealt.bag;
    previousRef.current = dealt.index;
    targetRef.current = dealt.index;
    predictionRef.current = null;
    setTarget(dealt.index);
    setPhase("draw");
    setMsLeft(ROUND_MS);
    setGained(0);
    setGuess(null);
    setRound((value) => value + 1);
    onRoundStartRef.current();
  }, [classCount]);

  useEffect(() => {
    if (!enabled || classCount <= 0) return;
    setScore(0);
    scoreRef.current = 0;
    setStreak(0);
    setBest(0);
    bagRef.current = [];
    previousRef.current = null;
    startRound();
  }, [enabled, classCount, startRound]);

  useEffect(() => {
    if (!enabled || phase !== "draw" || classCount <= 0) return;
    const started = performance.now();
    let hits = 0;
    const id = window.setInterval(() => {
      const left = Math.max(0, ROUND_MS - (performance.now() - started));
      setMsLeft(left);
      const current = predictionRef.current;
      const elapsed = performance.now() - started;
      const hit =
        elapsed >= ARM_MS &&
        current !== null &&
        isHit(current.probs, targetRef.current, RECOGNITION_THRESHOLD);
      hits = hit ? hits + 1 : 0;
      if (hits >= STABLE_HITS && current) {
        const confidence = current.probs[targetRef.current] ?? 0;
        const points = pointsFor(left, confidence);
        const nextScore = scoreRef.current + points;
        scoreRef.current = nextScore;
        setScore(nextScore);
        setBest((value) => Math.max(value, nextScore));
        setStreak((value) => value + 1);
        setGained(points);
        setPhase("success");
        window.clearInterval(id);
        return;
      }
      if (left <= 0) {
        setGuess(current ? argmax(current.probs) : null);
        setStreak(0);
        setPhase("fail");
        window.clearInterval(id);
      }
    }, 100);
    return () => window.clearInterval(id);
  }, [enabled, phase, round, classCount]);

  useEffect(() => {
    if (!enabled || (phase !== "success" && phase !== "fail")) return;
    const id = window.setTimeout(() => startRound(), 1300);
    return () => window.clearTimeout(id);
  }, [enabled, phase, round, startRound]);

  const skip = useCallback(() => {
    if (!enabled) return;
    setStreak(0);
    startRound();
  }, [enabled, startRound]);

  return {
    active: enabled && classCount > 0,
    phase,
    target,
    score,
    best,
    streak,
    msLeft,
    gained,
    guess,
    round,
    skip,
  };
}
