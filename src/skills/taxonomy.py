"""Canonical skill taxonomy and alias index.

Each skill has one canonical name, a category and the aliases that refer to
it. Aliases are matched case-insensitively on word boundaries, longest first.

Deliberately left out: one-letter or very ambiguous names ("C", "R", bare
"Go", "Spring", "Express", "Node", "REST") that would match ordinary English.
Their unambiguous forms ("golang", "spring boot", "express.js", "node.js",
"rest api") are included instead.
"""

from dataclasses import dataclass

from schemas.skills import SkillCategory as C


@dataclass(frozen=True)
class SkillDefinition:
    name: str
    category: C
    aliases: tuple[str, ...] = ()
    # False when the canonical name itself is too ambiguous to match in prose.
    match_name: bool = True
    # A broader skill this one proves, e.g. AWS Lambda experience is AWS experience.
    parent: str | None = None

    @property
    def all_forms(self) -> tuple[str, ...]:
        forms = tuple(a.lower() for a in self.aliases)
        return (self.name.lower(), *forms) if self.match_name else forms


SKILLS: tuple[SkillDefinition, ...] = (
    # Languages
    SkillDefinition("Python", C.LANGUAGE, ("python3", "python 3")),
    SkillDefinition("Java", C.LANGUAGE, ("core java",)),
    SkillDefinition("JavaScript", C.LANGUAGE, ("js", "ecmascript", "es6")),
    SkillDefinition("TypeScript", C.LANGUAGE),
    SkillDefinition("Go", C.LANGUAGE, ("golang", "go lang"), match_name=False),
    SkillDefinition("Rust", C.LANGUAGE),
    SkillDefinition("C++", C.LANGUAGE, ("cpp",)),
    SkillDefinition("C#", C.LANGUAGE, ("csharp", "c sharp")),
    SkillDefinition("Kotlin", C.LANGUAGE),
    SkillDefinition("Scala", C.LANGUAGE),
    SkillDefinition("Ruby", C.LANGUAGE),
    SkillDefinition("PHP", C.LANGUAGE),
    SkillDefinition("SQL", C.LANGUAGE),
    SkillDefinition("Bash", C.LANGUAGE, ("shell scripting", "shell script")),
    # Frameworks and libraries
    SkillDefinition("FastAPI", C.FRAMEWORK, ("fast api",)),
    SkillDefinition("Django", C.FRAMEWORK),
    SkillDefinition("Flask", C.FRAMEWORK),
    SkillDefinition("Streamlit", C.FRAMEWORK),
    SkillDefinition("Pydantic", C.FRAMEWORK),
    SkillDefinition("SQLAlchemy", C.FRAMEWORK),
    SkillDefinition("Celery", C.FRAMEWORK),
    SkillDefinition("Spring Boot", C.FRAMEWORK, ("springboot", "spring framework")),
    SkillDefinition("Node.js", C.FRAMEWORK, ("nodejs", "node js")),
    SkillDefinition("Express.js", C.FRAMEWORK, ("expressjs",)),
    SkillDefinition("React", C.FRAMEWORK, ("react.js", "reactjs")),
    SkillDefinition("React Native", C.FRAMEWORK),
    SkillDefinition("Angular", C.FRAMEWORK, ("angularjs",)),
    SkillDefinition("Vue.js", C.FRAMEWORK, ("vue", "vuejs")),
    SkillDefinition(".NET", C.FRAMEWORK, ("dotnet", "asp.net", ".net core")),
    SkillDefinition("pytest", C.TOOL),
    # Cloud
    SkillDefinition("AWS", C.CLOUD, ("amazon web services",)),
    SkillDefinition("AWS Lambda", C.CLOUD, ("lambda", "lambda functions"), parent="AWS"),
    SkillDefinition("Amazon S3", C.CLOUD, ("s3", "aws s3"), parent="AWS"),
    SkillDefinition(
        "Amazon API Gateway", C.CLOUD, ("api gateway", "aws api gateway"), parent="AWS"
    ),
    SkillDefinition("Amazon SQS", C.CLOUD, ("sqs", "aws sqs"), parent="AWS"),
    SkillDefinition("Amazon SNS", C.CLOUD, ("sns", "aws sns"), parent="AWS"),
    SkillDefinition("Amazon DynamoDB", C.DATABASE, ("dynamodb", "aws dynamodb"), parent="AWS"),
    SkillDefinition("Amazon EC2", C.CLOUD, ("ec2", "aws ec2"), parent="AWS"),
    SkillDefinition("Amazon ECS", C.CLOUD, ("ecs", "aws ecs", "fargate"), parent="AWS"),
    SkillDefinition("Amazon EKS", C.CLOUD, ("eks", "aws eks"), parent="AWS"),
    SkillDefinition("AWS Step Functions", C.CLOUD, ("step functions",), parent="AWS"),
    SkillDefinition("Amazon CloudWatch", C.CLOUD, ("cloudwatch",), parent="AWS"),
    SkillDefinition("AWS IAM", C.CLOUD, ("iam",), parent="AWS"),
    SkillDefinition("AWS SAM", C.DEVOPS, ("serverless application model",), parent="AWS"),
    SkillDefinition("AWS CloudFormation", C.DEVOPS, ("cloudformation",), parent="AWS"),
    SkillDefinition("Amazon Bedrock", C.DATA_AI, ("bedrock", "aws bedrock"), parent="AWS"),
    SkillDefinition("Google Cloud", C.CLOUD, ("gcp", "google cloud platform")),
    SkillDefinition(
        "Vertex AI", C.DATA_AI, ("vertexai", "google vertex ai"), parent="Google Cloud"
    ),
    SkillDefinition("Azure", C.CLOUD, ("microsoft azure",)),
    SkillDefinition("Firebase", C.CLOUD),
    # Databases
    SkillDefinition("PostgreSQL", C.DATABASE, ("postgres", "postgresql database")),
    SkillDefinition("MySQL", C.DATABASE),
    SkillDefinition("MongoDB", C.DATABASE, ("mongo",)),
    SkillDefinition("Redis", C.DATABASE),
    SkillDefinition("Elasticsearch", C.DATABASE, ("elastic search", "opensearch")),
    SkillDefinition("Oracle Database", C.DATABASE, ("oracle db", "oracle")),
    SkillDefinition("SQLite", C.DATABASE),
    # DevOps
    SkillDefinition("Docker", C.DEVOPS, ("dockerfile", "containerization")),
    SkillDefinition("Kubernetes", C.DEVOPS, ("k8s",)),
    SkillDefinition("Terraform", C.DEVOPS),
    SkillDefinition("Jenkins", C.DEVOPS),
    SkillDefinition("GitHub Actions", C.DEVOPS, ("github action",)),
    SkillDefinition("GitLab CI", C.DEVOPS, ("gitlab ci/cd",)),
    SkillDefinition("CI/CD", C.DEVOPS, ("ci cd", "continuous integration", "continuous delivery")),
    SkillDefinition("Git", C.TOOL),
    SkillDefinition("Linux", C.TOOL, ("unix",)),
    SkillDefinition("Kafka", C.DATA_AI, ("apache kafka",)),
    SkillDefinition("RabbitMQ", C.TOOL, ("rabbit mq",)),
    # Data and AI
    SkillDefinition("Machine Learning", C.DATA_AI, ("ml",)),
    SkillDefinition("Deep Learning", C.DATA_AI),
    SkillDefinition("Generative AI", C.DATA_AI, ("genai", "gen ai")),
    SkillDefinition("Large Language Models", C.DATA_AI, ("llm", "llms")),
    SkillDefinition("Prompt Engineering", C.DATA_AI),
    SkillDefinition(
        "RAG", C.DATA_AI, ("retrieval augmented generation", "retrieval-augmented generation")
    ),
    SkillDefinition("LangChain", C.DATA_AI),
    SkillDefinition("Pandas", C.DATA_AI),
    SkillDefinition("NumPy", C.DATA_AI),
    SkillDefinition("PyTorch", C.DATA_AI),
    SkillDefinition("TensorFlow", C.DATA_AI),
    SkillDefinition("scikit-learn", C.DATA_AI, ("sklearn", "scikit learn")),
    SkillDefinition("Apache Spark", C.DATA_AI, ("spark", "pyspark")),
    SkillDefinition("Airflow", C.DATA_AI, ("apache airflow",)),
    # Practices
    SkillDefinition(
        "REST APIs", C.PRACTICE, ("rest api", "restful", "restful apis", "restful services")
    ),
    SkillDefinition("GraphQL", C.PRACTICE),
    SkillDefinition("gRPC", C.PRACTICE),
    SkillDefinition("Microservices", C.PRACTICE, ("microservice", "micro services")),
    SkillDefinition("Serverless", C.PRACTICE, ("serverless architecture",)),
    SkillDefinition("System Design", C.PRACTICE),
    SkillDefinition("Unit Testing", C.PRACTICE, ("unit tests", "unit test")),
    SkillDefinition("Test-Driven Development", C.PRACTICE, ("tdd", "test driven development")),
    SkillDefinition("OAuth 2.0", C.PRACTICE, ("oauth", "oauth2")),
    SkillDefinition("Agile", C.PRACTICE, ("scrum",)),
    SkillDefinition(
        "Data Structures and Algorithms", C.PRACTICE, ("dsa", "data structures", "algorithms")
    ),
)


def _build_alias_index(skills: tuple[SkillDefinition, ...]) -> dict[str, SkillDefinition]:
    index: dict[str, SkillDefinition] = {}
    for skill in skills:
        for form in skill.all_forms:
            existing = index.get(form)
            if existing is not None and existing.name != skill.name:
                raise ValueError(
                    f"Alias '{form}' maps to both '{existing.name}' and '{skill.name}'"
                )
            index[form] = skill
    return index


ALIAS_INDEX: dict[str, SkillDefinition] = _build_alias_index(SKILLS)
SKILLS_BY_NAME: dict[str, SkillDefinition] = {s.name: s for s in SKILLS}

for _skill in SKILLS:
    if _skill.parent is not None and _skill.parent not in SKILLS_BY_NAME:
        raise ValueError(f"'{_skill.name}' has unknown parent '{_skill.parent}'")


def children_of(name: str) -> tuple[str, ...]:
    """Canonical names of skills whose parent is `name`."""
    return tuple(s.name for s in SKILLS if s.parent == name)
