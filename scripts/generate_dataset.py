"""
Dataset generator for storytellm (Aerna LLM)
Generates funny micro-stories using an LLM API.

Usage:
    python scripts/generate_dataset.py --num_stories 500 --output data/stories.jsonl

Requires ANTHROPIC_API_KEY env variable.
"""

import json
import argparse
import random
import os
from pathlib import Path

try:
    import anthropic
except ImportError:
    print("pip install anthropic")
    exit(1)

TOPICS = {
    "programming": {
        "en": [
            "a junior developer discovering git rebase for the first time",
            "an ML model that learns the wrong lesson from its training data",
            "a Stack Overflow answer from 2012 that still saves lives",
            "a bug that only appears on Fridays",
            "a developer who mass of comments explains nothing",
            "an AI chatbot that becomes too honest",
            "a code review that turns philosophical",
            "a production deploy at 4:59 PM on Friday",
            "a recursive function that becomes self-aware",
            "a developer who reads the documentation and finds it was wrong",
        ],
        "es": [
            "un junior que descubre git rebase por primera vez",
            "un modelo de ML que aprende la lección equivocada",
            "un bug que solo aparece los viernes",
            "una IA que se vuelve demasiado honesta",
            "un code review que se pone filosófico",
            "un deploy a producción a las 4:59 del viernes",
        ],
    },
    "science": {
        "en": [
            "a physics equation that proves something absurd",
            "Schrödinger's cat writing a Yelp review",
            "a chemistry experiment that accidentally creates something useful",
            "a math proof that's technically correct but emotionally devastating",
            "Newton's apple but in a modern context",
            "a biology student explaining evolution to their grandma",
            "a black hole with an unexpected personality",
            "a scientist who finally reads the abstract of their own paper",
            "two atoms having a breakup conversation",
            "a statistics class that predicts something ridiculous",
        ],
        "es": [
            "una ecuación de física que prueba algo absurdo",
            "el gato de Schrödinger escribiendo una reseña",
            "una prueba matemática correcta pero emocionalmente devastadora",
            "la manzana de Newton pero en contexto moderno",
            "un agujero negro con personalidad inesperada",
            "dos átomos teniendo una conversación de ruptura",
        ],
    },
    "history": {
        "en": [
            "Cleopatra giving modern dating advice",
            "a medieval knight trying to use a smartphone",
            "Socrates at a modern philosophy department meeting",
            "a Roman senator writing a LinkedIn post",
            "the inventor of the wheel getting a one-star review",
            "Shakespeare trying to tweet",
            "a pirate captain doing a TED talk on leadership",
            "Galileo dealing with peer review",
            "a philosopher who realizes their entire thesis is a dad joke",
            "Napoleon writing a self-help book",
        ],
        "es": [
            "Cleopatra dando consejos modernos de citas",
            "un caballero medieval intentando usar un smartphone",
            "Sócrates en una reunión de departamento de filosofía",
            "un senador romano escribiendo un post de LinkedIn",
            "Shakespeare intentando tuitear",
            "Napoleón escribiendo un libro de autoayuda",
        ],
    },
    "language": {
        "en": [
            "a comma that saves a life (literally)",
            "a translator having an existential crisis",
            "the Oxford comma starting a civil war",
            "a word that means opposite things in two languages",
            "autocorrect becoming sentient and judgmental",
            "a linguist at a party trying not to correct everyone",
            "a pun so bad it achieves greatness",
            "the letter 'Q' feeling left out",
            "a bilingual person forgetting a word in both languages simultaneously",
            "an etymology that reveals something hilariously dark",
        ],
        "es": [
            "una coma que salva una vida (literalmente)",
            "un traductor teniendo una crisis existencial",
            "el autocorrector volviéndose consciente y crítico",
            "un bilingüe que olvida una palabra en ambos idiomas a la vez",
            "una etimología que revela algo oscuramente gracioso",
            "un juego de palabras tan malo que es genial",
        ],
    },
}

SYSTEM_PROMPT = """You are a comedy writer who specializes in witty, wholesome micro-stories (3-6 sentences).

Your style:
- Clever wordplay and unexpected twists
- Warm and wholesome — never mean-spirited
- Educational undertone — the reader learns something while laughing
- Punchy endings that land with a smile

Rules:
- Write ONLY the story, nothing else. No title, no quotes, no commentary.
- Keep it to 3-6 sentences.
- The humor should come from cleverness, not shock value.
- Make it feel like a smart friend telling you something funny they noticed."""

SYSTEM_PROMPT_ES = """Eres un escritor de comedia que se especializa en micro-historias ingeniosas y wholesome (3-6 oraciones).

Tu estilo:
- Juegos de palabras inteligentes y giros inesperados
- Cálido y wholesome — nunca cruel
- Tono educativo — el lector aprende algo mientras se ríe
- Finales contundentes que sacan una sonrisa

Reglas:
- Escribe SOLO la historia, nada más. Sin título, sin comillas, sin comentarios.
- Mantén 3-6 oraciones.
- El humor viene de la inteligencia, no del shock.
- Que se sienta como un amigo listo contándote algo gracioso que notó."""


def generate_story(client, topic_prompt: str, lang: str) -> str | None:
    system = SYSTEM_PROMPT if lang == "en" else SYSTEM_PROMPT_ES

    if lang == "en":
        user_msg = f"Write a funny micro-story about: {topic_prompt}"
    else:
        user_msg = f"Escribe una micro-historia graciosa sobre: {topic_prompt}"

    try:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=300,
            system=system,
            messages=[{"role": "user", "content": user_msg}],
        )
        return response.content[0].text.strip()
    except Exception as e:
        print(f"  Error: {e}")
        return None


def build_training_example(story: str, topic: str, lang: str) -> dict:
    """Format as instruction-response pair for SFT training."""
    if lang == "en":
        instruction = random.choice([
            f"Tell me a funny story about {topic}.",
            f"Make me laugh with a short story about {topic}.",
            f"Write something funny about {topic}.",
            f"Give me a witty micro-story about {topic}.",
            f"I need a laugh. Tell me something about {topic}.",
        ])
    else:
        instruction = random.choice([
            f"Cuéntame una historia graciosa sobre {topic}.",
            f"Hazme reír con una historia corta sobre {topic}.",
            f"Escribe algo gracioso sobre {topic}.",
            f"Dame una micro-historia ingeniosa sobre {topic}.",
            f"Necesito reírme. Cuéntame algo sobre {topic}.",
        ])

    return {
        "instruction": instruction,
        "response": story,
        "topic": topic,
        "lang": lang,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate humor dataset for storytellm")
    parser.add_argument("--num_stories", type=int, default=500, help="Total stories to generate")
    parser.add_argument("--output", type=str, default="data/stories.jsonl", help="Output JSONL path")
    parser.add_argument("--spanish_ratio", type=float, default=0.3, help="Ratio of Spanish stories (0-1)")
    args = parser.parse_args()

    client = anthropic.Anthropic()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    num_es = int(args.num_stories * args.spanish_ratio)
    num_en = args.num_stories - num_es

    # Build prompt queue
    queue = []
    for topic_name, prompts in TOPICS.items():
        for prompt in prompts["en"]:
            queue.append((prompt, topic_name, "en"))
        for prompt in prompts["es"]:
            queue.append((prompt, topic_name, "es"))

    # Expand queue to match num_stories by cycling
    expanded = []
    while len(expanded) < args.num_stories:
        random.shuffle(queue)
        expanded.extend(queue)
    expanded = expanded[: args.num_stories]

    # Enforce language ratio
    en_items = [x for x in expanded if x[2] == "en"]
    es_items = [x for x in expanded if x[2] == "es"]

    # Rebalance if needed
    final_queue = en_items[:num_en] + es_items[:num_es]
    # If not enough of one language, fill from the other pool
    while len(final_queue) < args.num_stories:
        remaining = args.num_stories - len(final_queue)
        filler = random.choices(queue, k=remaining)
        final_queue.extend(filler)

    final_queue = final_queue[: args.num_stories]
    random.shuffle(final_queue)

    print(f"Generating {args.num_stories} stories ({num_en} EN / {num_es} ES)...")
    print(f"Output: {output_path}")
    print()

    generated = 0
    failed = 0

    with open(output_path, "w", encoding="utf-8") as f:
        for i, (prompt, topic, lang) in enumerate(final_queue):
            print(f"  [{i+1}/{args.num_stories}] ({lang.upper()}) {topic}: {prompt[:50]}...")
            story = generate_story(client, prompt, lang)

            if story:
                example = build_training_example(story, topic, lang)
                f.write(json.dumps(example, ensure_ascii=False) + "\n")
                generated += 1
            else:
                failed += 1

    print()
    print(f"Done! Generated: {generated}, Failed: {failed}")
    print(f"Saved to: {output_path}")

    # Cost estimate
    est_cost = generated * 0.0003  # ~300 tokens per story on haiku
    print(f"Estimated API cost: ~${est_cost:.2f}")


if __name__ == "__main__":
    main()
