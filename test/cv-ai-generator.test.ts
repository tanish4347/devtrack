import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ContributionClassification } from "@/types/cv-types";

const mocks = vi.hoisted(() => ({
  groqChatCompletion: vi.fn(),
}));

vi.mock("server-only", () => ({}));
vi.mock("@/lib/groq", () => ({
  groqChatCompletion: mocks.groqChatCompletion,
}));

import {
  cleanPlainText,
  generateResumeContent,
  safeParseJSON,
} from "@/lib/cv/cv-ai-generator";

const role = "Full Stack Developer";

const classification: ContributionClassification = {
  techStack: {
    languages: [
      {
        name: "TypeScript",
        confidence: "high",
        source: "language",
        occurrences: 5,
      },
    ],
    frameworks: [],
    tools: [],
  },
  domains: [],
  primaryDomain: "FullStack",
  repositoryAnalyses: [
    {
      name: "demo",
      nameWithOwner: "owner/demo",
      url: "https://github.com/owner/demo",
      description: "A sample project",
      detectedDomains: ["FullStack"],
      languages: ["TypeScript"],
      topics: ["nextjs"],
      complexity: "medium",
      prsMerged: 3,
      totalAdditions: 350,
      totalDeletions: 40,
      relevanceByRole: { [role]: 90 },
    },
  ],
  contributionScores: {
    totalPRsMerged: 3,
    totalCommits: 12,
    totalAdditions: 350,
    totalDeletions: 40,
    totalReposContributed: 1,
    totalIssues: 2,
    totalReviews: 1,
    avgPRSize: 130,
    topLanguages: ["TypeScript"],
  },
  generatedAt: "2026-01-01T00:00:00.000Z",
};

function modelReply(content: string): Response {
  return new Response(JSON.stringify({ choices: [{ message: { content } }] }), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  });
}

function queueModelReplies(...contents: string[]) {
  for (const content of contents) {
    mocks.groqChatCompletion.mockResolvedValueOnce(modelReply(content));
  }
}

describe("generateResumeContent", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.stubEnv("GROQ_API_KEY", "test-key");
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
  });

  it("safeParseJSON strips markdown fences and prose wrappers", () => {
    expect(safeParseJSON<{ a: number }>('```json\n{"a": 1}\n```')).toEqual({
      a: 1,
    });
    expect(
      safeParseJSON<number[]>("Here is the list: [1, 2, 3] done.")
    ).toEqual([1, 2, 3]);
    expect(safeParseJSON("not json")).toBeNull();
  });

  it("cleanPlainText removes preambles and wrapping quotes", () => {
    expect(
      cleanPlainText('Here is your summary: "Built scalable TypeScript apps."')
    ).toBe("Built scalable TypeScript apps.");
    expect(cleanPlainText("**Professional Summary:** Focused engineer.")).toBe(
      "Focused engineer."
    );
  });

  it("uses valid model output and filters unsupported technologies", async () => {
    queueModelReplies(
      JSON.stringify([
        {
          text: "Built a typed API",
          repository: "owner/demo",
          confidence: 92,
          technologies: ["TypeScript", "Unknown"],
        },
      ]),
      JSON.stringify([
        {
          name: "demo",
          description: "A role-relevant project",
          highlights: ["Shipped API improvements"],
          technologies: ["TypeScript", "Unknown"],
        },
      ]),
      "A full-stack engineer with experience building reliable TypeScript applications.",
      JSON.stringify({
        summary: 'Here is the summary: "Experienced with typed web apps."',
        skills: [{ category: "Languages", skills: ["TypeScript", "Unknown"] }],
      })
    );

    const result = await generateResumeContent(classification, role);

    expect(result.source).toBe("ai");
    expect(result.bulletPoints).toEqual([
      {
        text: "Built a typed API",
        repository: "owner/demo",
        confidence: 92,
        technologies: ["TypeScript"],
      },
    ]);
    expect(result.projectDescriptions[0]).toMatchObject({
      name: "demo",
      nameWithOwner: "owner/demo",
      technologies: ["TypeScript"],
    });
    expect(result.skillSummary).toBe("Experienced with typed web apps.");
    expect(result.skills).toEqual([
      { category: "Languages", skills: ["TypeScript"] },
    ]);
    for (const call of mocks.groqChatCompletion.mock.calls) {
      const init = call[1] as { signal?: AbortSignal } | undefined;
      expect(init?.signal).toBeInstanceOf(AbortSignal);
    }
  });

  it("safely filters malformed nested fields in model output", async () => {
    queueModelReplies(
      JSON.stringify([
        {
          text: "  Built a typed API  ",
          repository: 12,
          confidence: {},
          technologies: [null, {}, "TypeScript"],
        },
      ]),
      JSON.stringify([
        null,
        {
          name: {},
          nameWithOwner: "owner/demo",
          description: "A role-relevant project",
          highlights: [null, "Shipped API improvements"],
          technologies: [null, "TypeScript"],
        },
      ]),
      "A full-stack engineer with experience building reliable TypeScript applications.",
      JSON.stringify({
        summary: "Experienced with typed web application development.",
        skills: [null, { category: "Languages", skills: [null, "TypeScript"] }],
      })
    );

    const result = await generateResumeContent(classification, role);

    expect(result.source).toBe("ai");
    expect(result.bulletPoints).toEqual([
      {
        text: "Built a typed API",
        repository: "demo",
        confidence: 50,
        technologies: ["TypeScript"],
      },
    ]);
    expect(result.projectDescriptions[0]).toMatchObject({
      name: "demo",
      highlights: ["Shipped API improvements"],
      technologies: ["TypeScript"],
    });
    expect(result.skills).toEqual([
      { category: "Languages", skills: ["TypeScript"] },
    ]);
  });

  it("uses the repository description when AI output is whitespace-only", async () => {
    queueModelReplies(
      JSON.stringify([
        {
          text: "Built a typed API",
          repository: "owner/demo",
          confidence: 90,
          technologies: ["TypeScript"],
        },
      ]),
      JSON.stringify([
        {
          name: "demo",
          description: "   ",
          highlights: ["Shipped API improvements"],
          technologies: ["TypeScript"],
        },
      ]),
      "A full-stack engineer with experience building reliable TypeScript applications.",
      JSON.stringify({
        summary: "Experienced with typed web application development.",
        skills: [{ category: "Languages", skills: ["TypeScript"] }],
      })
    );

    const result = await generateResumeContent(classification, role);

    expect(result.projectDescriptions[0].description).toBe("A sample project");
  });

  it("falls back when the provider fails or model sections are unusable", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    vi.spyOn(console, "warn").mockImplementation(() => {});
    mocks.groqChatCompletion.mockRejectedValueOnce(
      new Error("provider unavailable")
    );
    queueModelReplies(
      "not valid JSON",
      "too short",
      JSON.stringify({ summary: 12, skills: [null] })
    );

    const result = await generateResumeContent(classification, role);

    expect(result.source).toBe("fallback");
    expect(result.bulletPoints.length).toBeGreaterThan(0);
    expect(result.bulletPoints[0].text).toContain("3 merged pull requests");
    expect(result.projectDescriptions[0].name).toBe("demo");
    expect(result.professionalSummary).toContain(role);
    expect(result.skills).toEqual([
      { category: "Languages", skills: ["TypeScript"] },
    ]);
  });

  it("omits trailing 'Proficient in .' when topLanguages is empty in fallback", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    vi.stubEnv("GROQ_API_KEY", "");

    const noLangs: ContributionClassification = {
      ...classification,
      contributionScores: {
        ...classification.contributionScores,
        topLanguages: [],
      },
    };

    const result = await generateResumeContent(noLangs, role);

    expect(result.source).toBe("fallback");
    expect(result.professionalSummary).not.toContain("Proficient in .");
    expect(mocks.groqChatCompletion).not.toHaveBeenCalled();
  });

  it("marks source='fallback' when one Groq call times out and the other three succeed", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    mocks.groqChatCompletion.mockImplementation(
      async (req: { messages: Array<{ content: string }> }) => {
        const prompt = req.messages[0].content;
        if (prompt.includes("RELEVANT PROJECTS:")) {
          throw new DOMException("Timed out", "TimeoutError");
        }
        if (prompt.includes("skills summary")) {
          return modelReply(
            JSON.stringify({
              summary: "Strong TypeScript skills.",
              skills: [{ category: "Languages", skills: ["TypeScript"] }],
            })
          );
        }
        if (prompt.includes("bullet points")) {
          return modelReply(
            JSON.stringify([
              {
                text: "Built a typed API",
                repository: "owner/demo",
                confidence: 95,
                technologies: ["TypeScript"],
              },
            ])
          );
        }
        return modelReply(
          "A full-stack engineer with experience building reliable TypeScript applications."
        );
      }
    );

    const result = await generateResumeContent(classification, role);

    expect(result.source).toBe("fallback");
    expect(result.bulletPoints[0].text).toBe("Built a typed API");
    expect(result.projectDescriptions).toHaveLength(1);
    expect(result.skillSummary).toBe("Strong TypeScript skills.");
  });
});

describe("rule-based resume grammar", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.stubEnv("GROQ_API_KEY", "");
    vi.spyOn(console, "warn").mockImplementation(() => {});
    vi.spyOn(console, "error").mockImplementation(() => {});
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
  });

  it.each([
    { languages: [], clause: "" },
    { languages: ["TypeScript"], clause: " using TypeScript" },
    {
      languages: ["TypeScript", "JavaScript", "Python", "Go"],
      clause: " using TypeScript, JavaScript, Python",
    },
  ])(
    "formats optional language clauses for $languages",
    async ({ languages, clause }) => {
      const input = structuredClone(classification);
      Object.assign(input.repositoryAnalyses[0], {
        languages,
        description: null,
        prsMerged: 0,
      });
      input.contributionScores.totalPRsMerged = 0;

      const result = await generateResumeContent(input, role);

      expect(result.bulletPoints[0].text).toBe(
        `Developed features for demo${clause}, contributing 350 lines of code.`
      );
      expect(result.projectDescriptions[0].description).toBe(
        `A medium-complexity project${clause}.`
      );
      expect(result.bulletPoints[0].technologies).toEqual(
        languages.slice(0, 3)
      );
      expect(result.projectDescriptions[0].technologies).toEqual(
        languages.slice(0, 5)
      );
      expect(mocks.groqChatCompletion).not.toHaveBeenCalled();
    }
  );

  it.each([
    {
      commits: 0,
      prs: 0,
      repos: 0,
      commitNoun: "commits",
      prNoun: "pull requests",
      repoNoun: "repositories",
    },
    {
      commits: 1,
      prs: 1,
      repos: 1,
      commitNoun: "commit",
      prNoun: "pull request",
      repoNoun: "repository",
    },
    {
      commits: 2,
      prs: 2,
      repos: 2,
      commitNoun: "commits",
      prNoun: "pull requests",
      repoNoun: "repositories",
    },
    {
      commits: 1,
      prs: 2,
      repos: 0,
      commitNoun: "commit",
      prNoun: "pull requests",
      repoNoun: "repositories",
    },
  ])(
    "inflects independent counts: $commits commits, $prs PRs, $repos repos",
    async ({ commits, prs, repos, commitNoun, prNoun, repoNoun }) => {
      const input = structuredClone(classification);
      input.repositoryAnalyses[0].prsMerged = prs;
      Object.assign(input.contributionScores, {
        totalCommits: commits,
        totalPRsMerged: prs,
        totalReposContributed: repos,
        avgPRSize: 0,
      });

      const result = await generateResumeContent(input, role);

      expect(result.professionalSummary).toContain(
        `Contributed ${commits} ${commitNoun} and ${prs} merged ${prNoun} across ${repos} ${repoNoun}.`
      );
      const overallBullets = result.bulletPoints.filter((bullet) =>
        bullet.text.startsWith("Merged ")
      );
      const prHighlights = result.projectDescriptions[0].highlights.filter(
        (highlight) => highlight.includes("pull request")
      );
      if (prs === 0) {
        expect(overallBullets).toEqual([]);
        expect(prHighlights).toEqual([]);
      } else {
        expect(overallBullets.map((bullet) => bullet.text)).toEqual([
          `Merged ${prs} ${prNoun} across ${repos} ${repoNoun}.`,
        ]);
        expect(result.bulletPoints[0].text).toBe(
          `Contributed ${prs} merged ${prNoun} to demo, adding 350 lines in TypeScript.`
        );
        expect(prHighlights).toEqual([`${prs} ${prNoun} merged`]);
      }
    }
  );

  it.each([0, 1, 2])(
    "formats %i added and average changed lines",
    async (lines) => {
      const input = structuredClone(classification);
      input.repositoryAnalyses[0].totalAdditions = lines;
      input.contributionScores.avgPRSize = lines;
      const noun = lines === 1 ? "line" : "lines";

      const result = await generateResumeContent(input, role);

      expect(result.bulletPoints[0].text).toBe(
        `Contributed 3 merged pull requests to demo${lines > 0 ? `, adding ${lines} ${noun}` : ""} in TypeScript.`
      );
      expect(result.bulletPoints[1].text).toBe(
        `Merged 3 pull requests across 1 repository${lines > 0 ? ` with an average size of ${lines} changed ${noun}` : ""}.`
      );
      expect(result.projectDescriptions[0].highlights).toContain(
        "3 pull requests merged"
      );
      expect(
        result.projectDescriptions[0].highlights.includes(
          `${lines} ${noun} added`
        )
      ).toBe(lines > 0);

      input.repositoryAnalyses[0].prsMerged = 0;
      input.contributionScores.totalPRsMerged = 0;
      const withoutPRs = await generateResumeContent(input, role);
      expect(withoutPRs.bulletPoints.map((bullet) => bullet.text)).toEqual(
        lines > 0
          ? [
              `Developed features for demo using TypeScript, contributing ${lines} ${noun} of code.`,
            ]
          : []
      );
    }
  );

  it.each(["missing key", "network error", "HTTP error", "unusable output"])(
    "keeps grammar correct after %s",
    async (failure) => {
      const input = structuredClone(classification);
      Object.assign(input.repositoryAnalyses[0], {
        languages: [],
        description: null,
        prsMerged: 1,
      });
      Object.assign(input.contributionScores, {
        totalCommits: 1,
        totalPRsMerged: 1,
        totalReposContributed: 1,
        topLanguages: [],
        avgPRSize: 0,
      });
      if (failure !== "missing key") vi.stubEnv("GROQ_API_KEY", "test-key");
      if (failure === "network error")
        mocks.groqChatCompletion.mockRejectedValue(new Error("offline"));
      if (failure === "HTTP error")
        mocks.groqChatCompletion.mockImplementation(
          async () => new Response("unavailable", { status: 503 })
        );
      if (failure === "unusable output")
        mocks.groqChatCompletion.mockImplementation(async () =>
          modelReply("unusable")
        );

      const result = await generateResumeContent(input, role);

      expect(result.source).toBe("fallback");
      expect(result.bulletPoints.map((bullet) => bullet.text)).toEqual([
        "Contributed 1 merged pull request to demo, adding 350 lines.",
        "Merged 1 pull request across 1 repository.",
      ]);
      expect(result.projectDescriptions[0].description).toBe(
        "A medium-complexity project."
      );
      expect(result.projectDescriptions[0].highlights).toContain(
        "1 pull request merged"
      );
      expect(result.professionalSummary).toBe(
        "Full Stack Developer with hands-on full-stack engineering experience. Contributed 1 commit and 1 merged pull request across 1 repository."
      );
      expect(mocks.groqChatCompletion).toHaveBeenCalledTimes(
        failure === "missing key" ? 0 : 4
      );
    }
  );

  it("preserves supplied repository descriptions in fallback", async () => {
    const input = structuredClone(classification);
    input.repositoryAnalyses[0].languages = [];

    const result = await generateResumeContent(input, role);

    expect(result.projectDescriptions[0].description).toBe("A sample project");
  });
});

describe("generateResumeContent with repeated model output", () => {
  const repoNames = ["api", "web", "cli", "docs", "infra"];

  const multiRepoClassification: ContributionClassification = {
    ...classification,
    techStack: {
      languages: classification.techStack.languages,
      frameworks: [
        { name: "React", confidence: "high", source: "topic", occurrences: 4 },
      ],
      tools: [
        {
          name: "Docker",
          confidence: "medium",
          source: "file_path",
          occurrences: 2,
        },
      ],
    },
    repositoryAnalyses: repoNames.map((name) => ({
      ...classification.repositoryAnalyses[0],
      name,
      nameWithOwner: `owner/${name}`,
      url: `https://github.com/owner/${name}`,
    })),
  };

  function project(name: string, nameWithOwner = `owner/${name}`) {
    return {
      name,
      nameWithOwner,
      description: `Built ${name}.`,
      highlights: ["Merged 3 pull requests"],
      technologies: ["TypeScript"],
    };
  }

  beforeEach(() => {
    vi.clearAllMocks();
    vi.stubEnv("GROQ_API_KEY", "test-key");
    vi.spyOn(console, "warn").mockImplementation(() => {});
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
  });

  // Replies are consumed in call order: bullets, projects, summary, skills.
  // An empty reply sends that section to the rule-based fallback.

  it("lists a repository once when the model describes it more than once", async () => {
    queueModelReplies(
      "",
      JSON.stringify([
        project("api"),
        project("web"),
        project("API"),
        project("unknown-name", "owner/web"),
      ]),
      "",
      ""
    );

    const { projectDescriptions } = await generateResumeContent(
      multiRepoClassification,
      role
    );

    expect(projectDescriptions.map((p) => p.nameWithOwner)).toEqual([
      "owner/api",
      "owner/web",
    ]);
  });

  it("keeps at most four project descriptions", async () => {
    queueModelReplies(
      "",
      JSON.stringify(repoNames.map((name) => project(name))),
      "",
      ""
    );

    const { projectDescriptions } = await generateResumeContent(
      multiRepoClassification,
      role
    );

    expect(projectDescriptions.map((p) => p.name)).toEqual([
      "api",
      "web",
      "cli",
      "docs",
    ]);
  });

  it("lists each skill once across all categories", async () => {
    queueModelReplies(
      "",
      "",
      "",
      JSON.stringify({
        summary: "TypeScript and React across the stack.",
        skills: [
          { category: "Languages", skills: ["TypeScript", "typescript"] },
          { category: "Frontend", skills: ["React", "TypeScript"] },
          { category: "Tooling", skills: ["Docker", "REACT"] },
          { category: "Repeats only", skills: ["Docker"] },
        ],
      })
    );

    const { skills } = await generateResumeContent(
      multiRepoClassification,
      role
    );

    expect(skills).toEqual([
      { category: "Languages", skills: ["TypeScript"] },
      { category: "Frontend", skills: ["React"] },
      { category: "Tooling", skills: ["Docker"] },
    ]);
  });
});
