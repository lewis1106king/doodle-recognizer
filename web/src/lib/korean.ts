function jongseong(word: string): number {
  const last = word.trim().at(-1);
  if (!last) return 0;
  const code = last.charCodeAt(0);
  if (code < 0xac00 || code > 0xd7a3) return 0;
  return (code - 0xac00) % 28;
}

export function pastCopula(word: string): string {
  return jongseong(word) === 0 ? `${word}였어요` : `${word}이었어요`;
}

export function missMessage(target: string, guess: string | null): string {
  const answer = `정답은 ${pastCopula(target)}.`;
  if (!guess || guess === target) return `${answer} 거의 알아봤어요.`;
  return `${answer} 모델의 예측은 ${pastCopula(guess)}.`;
}
