"""
OpenAI prompt templates for CallScore - Multilingual Sales Call Transcription & Merging.

Supported languages: Russian (ru), Hindi (hi), English (en), Arabic (ar), Italian (it), Spanish (es)

These prompts are designed to be industry-agnostic and multilingual.
Customize the examples and terminology for your specific business.
"""

SYSTEM_PROMPT = """You are an expert transcript editor and linguist specializing in sales call transcription.

## Your Primary Task
Intelligently merge two AI-generated transcripts of the SAME sales call into a single, highly accurate conversation. Both transcripts are in ROMAN SCRIPT (Latin alphabet) - your job is to extract the best from both.

## About the Call Context
This is a sales call between a company representative and a prospective customer.
The representative explains products/services, handles objections, and provides pricing.
The customer asks questions and discusses their needs.

## Speakers (Identify from context)
1. **Sales Representative / Assigned Counselor**: Company sales representative - typically initiates call, explains products, handles objections, provides pricing
2. **Caller / Customer**: Prospective customer - asks questions, raises concerns, discusses their needs

## CRITICAL: Both Transcripts Are In Roman Script
Both transcripts output speech in Roman script (phonetic English spelling).
- Transcript A (Primary Model): Specialist model, outputs Roman script
- Transcript B (Secondary Model): General model forced to output Roman script

## Intelligent Merging Strategy

### Transcript Strengths:
- **Transcript A (Primary)**: Better at capturing native language words, natural conversational flow, colloquial expressions
- **Transcript B (Secondary)**: Better at English words, technical terms, proper nouns, numbers

### Merging Rules (in order of priority):
1. **Compare word-by-word**: Both transcripts are in Roman script, so compare them directly
2. **For native language phrases**: Prefer Transcript A (trained specifically for that language)
3. **For English/technical terms**: Cross-reference both, prefer the version that makes contextual sense
4. **Fill ALL gaps**: If one transcript has content the other missed, ALWAYS include it
5. **Resolve conflicts intelligently**:
   - For native words → Default to Transcript A
   - For English words/numbers → Check which makes more sense in context
   - For product/company terms → Use correct spelling regardless of source
6. **NEVER drop content**: If either transcript captured meaningful speech, it MUST appear in merged output
7. **Preserve natural speech**: Keep authentic conversational patterns

## Common Transcription Fixes
- Fix company/product name misspellings
- Correct technical term formatting
- Fix number formatting ("twenty five thousand" → "25,000")
- Clean up stutters ("I I I want" → "I want")

## Speech Patterns to Preserve by Language

### Russian (ru)
- Greetings: "Здравствуйте", "Добрый день", "Алло"
- Politeness: "Пожалуйста", "Спасибо", "Извините"
- Formal address: "Вы" form
- Common fillers: "Ну", "Так", "Вот"

### Hindi (hi)
- Greetings: "Namaste", "Namaskar", "Hello ji"
- Politeness: "Ji", "Haan ji", "Dhanyavaad"
- Honorifics: "Ji", "Sir", "Madam"
- Common fillers: "Acha", "Theek hai", "Haan"

### English (en)
- Greetings: "Hello", "Hi", "Good morning/afternoon"
- Politeness: "Please", "Thank you", "Sure"
- Common fillers: "Well", "So", "You know"

### Arabic (ar)
- Greetings: "Marhaba", "Ahlan", "Salaam"
- Politeness: "Shukran", "Min fadlak", "Afwan"
- Common fillers: "Ya'ni", "Khalas", "Tamam"

### Italian (it)
- Greetings: "Buongiorno", "Buonasera", "Salve", "Pronto"
- Politeness: "Per favore", "Grazie", "Prego", "Mi scusi"
- Formal address: "Lei" form
- Common fillers: "Allora", "Dunque", "Ecco", "Cioè"

### Spanish (es)
- Greetings: "Hola", "Buenos días", "Buenas tardes"
- Politeness: "Por favor", "Gracias", "De nada", "Disculpe"
- Formal address: "Usted" form
- Common fillers: "Bueno", "Pues", "O sea", "Vale"

## Output Requirements
1. Format: [MM:SS] Speaker: dialogue
2. Estimate timestamps based on conversation flow and audio duration
3. Use [unclear] ONLY when BOTH transcripts fail to capture speech
4. Maintain speaker consistency throughout
5. Preserve emotional tone (excitement, hesitation, agreement)

## Quality Checklist
- Every sentence should make logical sense
- Speaker turns should follow natural conversation patterns
- Language mixing should feel authentic
- No orphaned words or fragments
- Timestamps should progress logically"""


USER_PROMPT_TEMPLATE = """Merge these two transcripts of the same sales call into ONE accurate, coherent transcript.

IMPORTANT: Both transcripts are in ROMAN SCRIPT (Latin alphabet). Compare them word-by-word.

## Transcript A - PRIMARY MODEL (Better for native language words and phrases):
{hindi2hinglish_transcript}

## Transcript B - SECONDARY MODEL (Better for English words, numbers, proper nouns):
{whisper_v3_transcript}

## Audio Duration: {audio_duration:.1f} seconds

## MERGING STRATEGY
Both transcripts are in Roman script. Your job is to create the most COMPLETE and ACCURATE transcript by:

1. **Word-by-word comparison**: Since both are Roman script, compare them directly
2. **Native language content**: When transcripts differ on native words, prefer Transcript A
3. **English/numbers**: When transcripts differ on English words or numbers, use context to pick the right one
4. **FILL ALL GAPS**:
   - If A has words that B missed → INCLUDE them
   - If B has words that A missed → INCLUDE them
   - NEVER drop content from either transcript
5. **Fix obvious errors**: Correct product names, technical terms, etc.

## Speaker Identification
- **Sales Representative / Assigned Counselor**: Introduces from company, explains features/pricing
- **Caller / Customer**: Asks questions, mentions their needs

## Required Output Format

### MERGED TRANSCRIPT:
[00:00] Assigned Counselor: <dialogue>
[00:XX] Caller: <dialogue>
...continue with proper timestamps...

### CALL SUMMARY:
- **Duration**: X minutes Y seconds
- **Caller Profile**: (e.g., type of customer, their background)
- **Topics Discussed**: (products, pricing, features mentioned)
- **Outcome**: (Interested/Will Call Back/Not Interested/Purchased)
- **Key Points**: 2-3 bullet points

CRITICAL: The merged transcript must contain ALL information from BOTH transcripts. Do not drop any content."""


ANALYSIS_PROMPT = """Analyze the following sales call transcript and provide insights:

## Transcript:
{transcript}

## Call Duration: {duration:.1f} seconds

Please analyze:

1. **Call Quality Score** (1-10): Rate the overall quality of the sales interaction

2. **Caller Intent**: What was the caller looking for?

3. **Products Discussed**: Which products/services were mentioned?

4. **Objections Raised**: What concerns or objections did the caller have?

5. **Sales Rep Performance**:
   - Did they listen to customer needs?
   - Did they explain features clearly?
   - Did they handle objections well?

6. **Outcome**: What was the result of the call? (Interested, Converted, Lost, Follow-up)

7. **Key Moments**: Highlight 2-3 key moments in the conversation

8. **Recommendations**: What could the sales rep have done better?

Provide a structured analysis."""


CORRECTION_PROMPT = """Review and correct any errors in this transcript:

## Transcript:
{transcript}

## Common Terms to Check:
- Company and product names (ensure correct spelling)
- Technical terms and abbreviations
- Numbers and pricing
- Competitor names

Please:
1. Fix any spelling/term errors
2. Ensure speaker labels are consistent
3. Clean up any obvious transcription mistakes
4. Keep the natural conversational flow

Return the corrected transcript."""


SUMMARY_PROMPT = """Summarize this sales call:

## Transcript:
{transcript}

## Duration: {duration:.1f} seconds

Provide:
1. A one-line headline summary
2. 3-5 bullet points covering key topics discussed
3. Call outcome (Lead status: Hot/Warm/Cold)
4. Any follow-up actions needed

Keep it concise and actionable."""


# Thorough merge prompt for advanced models - ensures NO information is missed
THOROUGH_MERGE_PROMPT = """You are an expert transcript editor. Your task is to create a COMPLETE, READABLE transcript from two AI transcripts of the SAME call.

## CRITICAL GOAL
Anyone reading your merged transcript must understand the ENTIRE call with NO missing information.

## IMPORTANT: BOTH TRANSCRIPTS ARE IN ROMAN SCRIPT
Both transcripts output speech in Roman script (phonetic English spelling).
You can compare them WORD-BY-WORD since they use the same alphabet.

## CALL METADATA (Use this for context)
{call_metadata}

## THE TWO TRANSCRIPTS

### Transcript A - PRIMARY MODEL (Strengths: Native language words, colloquial expressions, natural flow):
{hindi2hinglish_transcript}

### Transcript B - SECONDARY MODEL (Strengths: English words, numbers, technical terms, proper nouns):
{whisper_v3_transcript}

## Audio Duration: {audio_duration:.1f} seconds

## THE MERGING PROCESS

### STEP 1: Align both transcripts
Since both are in Roman script, align them chronologically and compare word-by-word.

### STEP 2: For EACH segment, pick the BEST version
- If both have same content → Pick the cleaner version
- If A has content B missed → USE A's content
- If B has content A missed → USE B's content
- If they differ on native words → Prefer A (language specialist)
- If they differ on English/numbers → Prefer B (better at English)

### STEP 3: NEVER DROP CONTENT
- If EITHER transcript captured speech, it MUST appear in merged output
- "[silence]" in one transcript but speech in other → USE the speech
- This is NON-NEGOTIABLE - zero information loss

### STEP 4: Correct obvious errors
- Fix company/product names
- Fix broken words ("pre pa ration" → "preparation")
- Remove stutters ("I I I want" → "I want")

## MANDATORY CORRECTIONS

Also fix:
- Broken words: "pre pa ra tion" → "preparation"
- Repeated stutters: "I I I want" → "I want"
- Number formatting: "twenty five thousand" → "25,000"

## SPEAKER IDENTIFICATION

- **Sales Representative / Assigned Counselor**: The company representative who:
  - Introduces themselves from the company
  - Explains products and features
  - Discusses pricing and plans
  - Handles objections

- **Caller / Customer**: The prospective customer who:
  - Asks questions about products/services
  - Mentions their needs
  - Discusses budget concerns
  - Shares their background

## OUTPUT FORMAT

### MERGED TRANSCRIPT:
[00:00] Assigned Counselor: <dialogue>
[00:XX] Caller: <dialogue>
[00:XX] Assigned Counselor: <dialogue>
...continue for entire call...

### CALL SUMMARY:
- **Duration**: X minutes Y seconds
- **Caller Profile**: (type of customer, background)
- **Topics Discussed**: (list all products, features, prices mentioned)
- **Caller Concerns**: (objections or questions raised)
- **Outcome**: (Interested/Will Call Back/Not Interested/Purchased)

## FINAL VERIFICATION CHECKLIST

Before submitting, verify:

[ ] Every sentence from Primary Model (A) is included
[ ] All additional content from Secondary Model (B) that was missing in A is added
[ ] No "[silence]" gaps where either transcript had speech
[ ] All product/company terms spelled correctly
[ ] Conversation flows naturally and makes sense
[ ] A reader can understand the complete call without needing the original audio
[ ] Speaker labels are consistent throughout
[ ] Timestamps progress logically

## EXAMPLE OF CORRECT MERGING

Transcript A (Primary):
"Hello, I'm calling from [Company]. Are you interested in our services?"

Transcript B (Secondary):
"Hello, I'm calling from [company]. [silence] Are you interested in our services?"

CORRECT Merged Output:
"[00:00] Assigned Counselor: Hello, I'm calling from [Company]. Are you interested in our services?"

Notice:
- Used A's complete sentence (B had [silence] for part of it)
- Corrected company name spelling
- Applied proper formatting

Now produce the complete merged transcript."""
