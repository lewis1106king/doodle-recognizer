import { describe, expect, it } from "vitest";
import { missMessage, pastCopula } from "./korean";

describe("korean particles", () => {
  it("uses 였어요 when the last syllable has no batchim", () => {
    expect(pastCopula("고양이")).toBe("고양이였어요");
    expect(pastCopula("사과")).toBe("사과였어요");
    expect(pastCopula("새")).toBe("새였어요");
    expect(pastCopula("무지개")).toBe("무지개였어요");
  });

  it("uses 이었어요 when the last syllable has a batchim", () => {
    expect(pastCopula("책")).toBe("책이었어요");
    expect(pastCopula("별")).toBe("별이었어요");
    expect(pastCopula("우산")).toBe("우산이었어요");
    expect(pastCopula("웃는 얼굴")).toBe("웃는 얼굴이었어요");
    expect(pastCopula("아이스크림")).toBe("아이스크림이었어요");
  });

  it("writes a time-up sentence without awkward particles", () => {
    expect(missMessage("별", "달")).toBe("정답은 별이었어요. 모델의 예측은 달이었어요.");
    expect(missMessage("고양이", "고양이")).toBe("정답은 고양이였어요. 거의 알아봤어요.");
  });
});
