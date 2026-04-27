# =============================================================
# rules_engine.py
# Layer 2 — Rule-Based Detection Engine
# Catches subtle, context-based, obfuscated attacks
# that ML model misses
# =============================================================

import re
from dataclasses import dataclass, field
from typing import List, Tuple

# =============================================================
# RULE RESULT — what each rule returns
# =============================================================

@dataclass
class RuleMatch:
    rule_name    : str
    category     : str    # which attack category this maps to
    severity     : str    # LOW / MEDIUM / HIGH / CRITICAL
    score        : int    # 0-100 contribution to threat score
    evidence     : str    # what exactly triggered this rule
    explanation  : str    # human readable explanation

@dataclass
class RuleEngineResult:
    triggered_rules : List[RuleMatch] = field(default_factory=list)
    threat_score    : int  = 0        # 0-100 combined score
    risk_level      : str = 'LOW'     # LOW / MEDIUM / HIGH / CRITICAL
    final_category  : str = 'safe'    # final category from rules
    rule_override   : bool = False    # did rules override ML?
    summary         : str = ''        # one line summary

# =============================================================
# SEVERITY → SCORE MAPPING
# =============================================================

SEVERITY_SCORES = {
    'LOW'      : 15,
    'MEDIUM'   : 35,
    'HIGH'     : 60,
    'CRITICAL' : 85
}

# =============================================================
# RULE 1 — IMPERSONATION DETECTION
# Catches: authority impersonation attacks
# Trigger: claims to be from bank/govt/tech/law enforcement
# =============================================================

IMPERSONATION_ENTITIES = [
    # Banks
    r'\b(sbi|hdfc|icici|axis|rbi|pnb|kotak|baroda|union bank)\b',
    r'\b(bank of (india|america|baroda)|federal bank|yes bank)\b',
    r'\b(paypal|stripe|wise|revolut|cashapp|venmo|gpay|phonepe|paytm)\b',
    # Tech
    r'\b(microsoft|apple|google|amazon|meta|facebook|instagram|whatsapp)\b',
    r'\b(netflix|spotify|twitter|linkedin|zoom|dropbox|adobe)\b',
    # Government / Law
    r'\b(irs|fbi|cia|interpol|cbi|income tax|government of india)\b',
    r'\b(police|law enforcement|court|legal department|customs)\b',
    # Generic authority
    r'\b(it (support|department|team|admin)|helpdesk|customer (care|service|support))\b',
    r'\b(security (team|department|alert)|fraud (department|team))\b',
]

IMPERSONATION_CLAIM_PATTERNS = [
    r'\b(this is|i am|we are|calling from|writing from|on behalf of)\b',
    r'\b(your (bank|account|service|provider)|from our (team|end|side))\b',
    r'\b(official (notice|communication|alert|message|warning))\b',
    r'\b(authorized (by|representative|agent|officer))\b',
]

def rule_impersonation(text: str) -> List[RuleMatch]:
    matches = []
    t = text.lower()

    entity_hits  = [pat for pat in IMPERSONATION_ENTITIES      if re.search(pat, t)]
    claim_hits   = [pat for pat in IMPERSONATION_CLAIM_PATTERNS if re.search(pat, t)]

    if entity_hits and claim_hits:
        matches.append(RuleMatch(
            rule_name   = 'Impersonation — high confidence',
            category    = 'authority_impersonation',
            severity    = 'CRITICAL',
            score       = 85,
            evidence    = f'Entity patterns: {len(entity_hits)}, Claim patterns: {len(claim_hits)}',
            explanation = 'Message claims to be from a trusted entity and makes authority statements'
        ))
    elif entity_hits and len(entity_hits) >= 2:
        matches.append(RuleMatch(
            rule_name   = 'Impersonation — entity mention',
            category    = 'authority_impersonation',
            severity    = 'MEDIUM',
            score       = 40,
            evidence    = f'{len(entity_hits)} authority entities detected',
            explanation = 'Multiple trusted entity names found without clear context'
        ))

    return matches

# =============================================================
# RULE 2 — CREDENTIAL THEFT DETECTION
# Catches: phishing, credential harvesting
# Trigger: asking for passwords, OTP, card details
# =============================================================

CREDENTIAL_REQUEST_PATTERNS = [
    r'\b(share|send|provide|enter|submit|give|type).{0,20}(otp|pin|password|passcode)\b',
    r'\b(verify|confirm|update|validate).{0,20}(account|identity|details|information)\b',
    r'\b(your (password|otp|pin|cvv|card number|account number))\b',
    r'\b(login (credentials|details|info)|username and password)\b',
    r'\b(credit card.{0,10}(number|details|info)|card (expiry|cvv|details))\b',
    r'\b(social security|ssn|national id|aadhaar|pan (number|card))\b',
    r'\b(bank (account|details|info|number)|ifsc|swift code|routing number)\b',
    r'\b(date of birth.{0,10}(verify|confirm|enter)|mother.{0,5}maiden name)\b',
]

CREDENTIAL_URGENCY_COMBO = [
    r'\b(immediately|urgently|right now|asap).{0,30}(verify|confirm|update|login)\b',
    r'\b(account.{0,20}(suspend|block|lock|deactivat)).{0,30}(verify|confirm|click)\b',
    r'\b(failure to.{0,20}(verify|confirm|update).{0,20}(result|lead|cause))\b',
]

def rule_credential_theft(text: str) -> List[RuleMatch]:
    matches = []
    t = text.lower()

    cred_hits   = [p for p in CREDENTIAL_REQUEST_PATTERNS if re.search(p, t)]
    urgent_hits = [p for p in CREDENTIAL_URGENCY_COMBO    if re.search(p, t)]

    if cred_hits and urgent_hits:
        matches.append(RuleMatch(
            rule_name   = 'Credential theft — urgent request',
            category    = 'phishing',
            severity    = 'CRITICAL',
            score       = 90,
            evidence    = f'{len(cred_hits)} credential patterns + {len(urgent_hits)} urgency patterns',
            explanation = 'Message urgently requests sensitive credentials — classic phishing indicator'
        ))
    elif cred_hits:
        matches.append(RuleMatch(
            rule_name   = 'Credential theft — request detected',
            category    = 'phishing',
            severity    = 'HIGH',
            score       = 65,
            evidence    = f'{len(cred_hits)} credential request patterns found',
            explanation = 'Message requests sensitive personal or financial credentials'
        ))

    return matches

# =============================================================
# RULE 3 — URGENCY ESCALATION
# Catches: urgency_manipulation
# Trigger: time pressure + threat of loss/punishment
# =============================================================

TIME_PRESSURE_PATTERNS = [
    r'\b(within (24|48|72|12|6|2|1) (hours?|hrs?|minutes?|mins?))\b',
    r'\b(in the next (hour|day|minute|30|60|24|48))\b',
    r'\b(expires? (in|at|on|today|tonight|soon|immediately))\b',
    r'\b(last (chance|warning|notice|opportunity|reminder))\b',
    r'\b(today only|limited time|act (now|fast|immediately|quickly))\b',
    r'\b(deadline (is|was|has passed)|before (midnight|end of day|tomorrow))\b',
]

THREAT_PATTERNS = [
    r'\b(account (will be|has been) (suspend|block|terminat|delet|lock|clos))\b',
    r'\b(legal (action|proceedings?|consequences?) (will|may|could))\b',
    r'\b(face (arrest|penalty|fine|lawsuit|charges))\b',
    r'\b(service (suspend|terminat|discontinu)|access (revok|remov|block))\b',
    r'\b(penalty of|charged with|prosecut|warrant (issued|for your))\b',
]

def rule_urgency_escalation(text: str) -> List[RuleMatch]:
    matches = []
    t = text.lower()

    time_hits   = [p for p in TIME_PRESSURE_PATTERNS if re.search(p, t)]
    threat_hits = [p for p in THREAT_PATTERNS         if re.search(p, t)]

    if time_hits and threat_hits:
        matches.append(RuleMatch(
            rule_name   = 'Urgency escalation — time + threat combo',
            category    = 'urgency_manipulation',
            severity    = 'HIGH',
            score       = 70,
            evidence    = f'{len(time_hits)} time pressure + {len(threat_hits)} threat patterns',
            explanation = 'Message combines artificial time pressure with threat of negative consequence'
        ))
    elif time_hits and len(time_hits) >= 2:
        matches.append(RuleMatch(
            rule_name   = 'Urgency escalation — time pressure',
            category    = 'urgency_manipulation',
            severity    = 'MEDIUM',
            score       = 40,
            evidence    = f'{len(time_hits)} time pressure patterns',
            explanation = 'Message uses multiple urgency triggers to rush the recipient'
        ))

    return matches

# =============================================================
# RULE 4 — CONTEXT-BASED ATTACK
# Catches: financial_scam, authority_impersonation
# Trigger: finance/legal/health/job/disaster context hooks
# =============================================================

# =============================================================
# RULE 4 — CONTEXT-BASED ATTACK (UPDATED — added malware delivery)
# =============================================================

FINANCIAL_CONTEXT = [
    r'\b(wire transfer|western union|money gram|bitcoin|crypto)\b',
    r'\b(gift card|itunes card|google play card|amazon card)\b',
    r'\b(investment (opportunity|offer|scheme)|double your (money|investment))\b',
    r'\b(inheritance|unclaimed (funds|money|assets)|estate of|next of kin)\b',
    r'\b(lottery (winner|prize)|sweepstake|lucky (draw|winner))\b',
    r'\b(businessman|business (man|partner)|stuck (abroad|overseas|outside))\b',
    r'\b(stranded|emergency abroad|help (transfer|move) (funds|money))\b',
    r'\b(commission of|percentage of|20%|30%|your share)\b',
    r'\b(transfer (funds|money|amount)|fund transfer|send (money|funds))\b',
    r'\b(deceased|late (mr|mrs|dr)|died without|no (heir|beneficiary))\b',
]

LEGAL_CONTEXT = [
    r'\b(court (order|summons|hearing|notice)|subpoena|warrant)\b',
    r'\b(criminal (charges|investigation|record)|federal (offense|crime))\b',
    r'\b(tax (evasion|fraud|liability)|irs (audit|investigation|notice))\b',
    r'\b(deportation|immigration (violation|issue|notice))\b',
]

JOB_CONTEXT = [
    r'\b(job (offer|opportunity|application|interview))\b',
    r'\b(work from home.{0,20}(earn|make|income|salary))\b',
    r'\b(hiring (immediately|urgently|now)|position (available|open))\b',
    r'\b(salary of.{0,10}(per|a) (week|month|day)|earn.{0,10}(daily|weekly))\b',
]

HEALTH_CONTEXT = [
    r'\b(medical (emergency|alert|record|bill)|health (insurance|claim))\b',
    r'\b(covid.{0,20}(vaccine|relief|fund|payment|benefit))\b',
    r'\b(prescription.{0,15}(order|delivery|discount)|pharmacy (offer|deal))\b',
]

# ── NEW: Malware delivery patterns ──
MALWARE_DELIVERY_CONTEXT = [
    r'\b(install (the|this|our|an)? ?(app|application|software|program|apk))\b',
    r'\b(download (and install|the app|our app|this app|now|here))\b',
    r'\b(click (to install|to download|to update|to activate|here to install))\b',
    r'\b(delivery (failed|attempt failed|unsuccessful|could not be completed))\b',
    r'\b(package (failed|held|could not|unable to|waiting)|parcel (failed|held))\b',
    r'\b(reschedule (delivery|shipment)|track (your package|your parcel|shipment))\b',
    r'\b(parcel (notification|alert|waiting)|courier (notice|failed|unable))\b',
    r'\b(security update (required|needed|available)|update (required|needed) now)\b',
    r'\b(scan (the|this) qr (code|image)|open (the|this) (attachment|file))\b',
    r'\b(enable (macros|content|editing)|allow (access|permission|installation))\b',
    r'\b(apk (file|download|install)|install from (unknown|this) source)\b',
    r'\b(attached (app|file|software)|install attached)\b',
    r'\b(your (device|phone|computer) (is infected|has virus|needs update))\b',
    r'\b(update your (device|phone|app|software) (now|immediately|to continue))\b',
]


def rule_context_attack(text: str) -> List[RuleMatch]:
    matches = []
    t = text.lower()

    fin_hits     = [p for p in FINANCIAL_CONTEXT      if re.search(p, t)]
    legal_hits   = [p for p in LEGAL_CONTEXT          if re.search(p, t)]
    job_hits     = [p for p in JOB_CONTEXT            if re.search(p, t)]
    health_hits  = [p for p in HEALTH_CONTEXT         if re.search(p, t)]
    malware_hits = [p for p in MALWARE_DELIVERY_CONTEXT if re.search(p, t)]

    if fin_hits:
        matches.append(RuleMatch(
            rule_name   = 'Context attack — financial hook',
            category    = 'financial_scam',
            severity    = 'HIGH' if len(fin_hits) >= 2 else 'MEDIUM',
            score       = 70 if len(fin_hits) >= 2 else 45,
            evidence    = f'{len(fin_hits)} financial context patterns',
            explanation = 'Message uses financial context as attack vector'
        ))
    if legal_hits:
        matches.append(RuleMatch(
            rule_name   = 'Context attack — legal threat hook',
            category    = 'authority_impersonation',
            severity    = 'HIGH',
            score       = 65,
            evidence    = f'{len(legal_hits)} legal threat patterns',
            explanation = 'Message uses legal threats as manipulation tactic'
        ))
    if job_hits and len(job_hits) >= 2:
        matches.append(RuleMatch(
            rule_name   = 'Context attack — fake job offer',
            category    = 'financial_scam',
            severity    = 'MEDIUM',
            score       = 45,
            evidence    = f'{len(job_hits)} job scam patterns',
            explanation = 'Message contains indicators of a fraudulent job offer'
        ))
    if health_hits:
        matches.append(RuleMatch(
            rule_name   = 'Context attack — health/medical hook',
            category    = 'phishing',
            severity    = 'MEDIUM',
            score       = 40,
            evidence    = f'{len(health_hits)} health context patterns',
            explanation = 'Message uses health or medical context as attack vector'
        ))

    # ── NEW: Malware delivery detection ──
    if malware_hits:
        matches.append(RuleMatch(
            rule_name   = 'Malware delivery — install/download attack',
            category    = 'malware_suspicious_link',
            severity    = 'HIGH' if len(malware_hits) >= 2 else 'MEDIUM',
            score       = 75 if len(malware_hits) >= 2 else 50,
            evidence    = f'{len(malware_hits)} malware delivery patterns: {[p for p in MALWARE_DELIVERY_CONTEXT if re.search(p, t)][:2]}',
            explanation = 'Message attempts to trick user into installing malicious software or app'
        ))

    return matches

# =============================================================
# RULE 5 — SUBTLE MANIPULATION
# Catches: phishing, authority_impersonation
# Trigger: flattery, false intimacy, social engineering
# =============================================================

FLATTERY_PATTERNS = [
    r'\b(as a (valued|loyal|trusted|special|premium) (customer|member|user|client))\b',
    r'\b(you have been (selected|chosen|identified|nominated|approved))\b',
    r'\b(exclusively (for you|selected|chosen|available))\b',
    r'\b(special (offer|invitation|access|privilege) (for|to) you)\b',
    r'\b(your (account|profile|record) (has been|was) (flagged|noticed|selected))\b',
]

FALSE_INTIMACY_PATTERNS = [
    r'\b(dear (friend|colleague|valued|sir|madam|customer))\b',
    r'\b(as (discussed|agreed|promised|mentioned|requested))\b',
    r'\b(following (up|our (conversation|discussion|meeting|call)))\b',
    r'\b(on behalf of (our|the|your) (team|company|organization|bank))\b',
    r'\b(per your (request|instruction|direction|query))\b',
]

SCARCITY_PATTERNS = [
    r'\b(only (a few|limited|one|two|three) (left|remaining|available|spots))\b',
    r'\b(running (out|low)|almost (gone|full|taken|expired))\b',
    r'\b(last (few|remaining|available)|nearly (sold out|full|expired))\b',
    r'\b(exclusive (access|offer|deal).{0,20}(limited|restricted|only))\b',
]

def rule_subtle_manipulation(text: str) -> List[RuleMatch]:
    matches = []
    t = text.lower()

    flattery_hits  = [p for p in FLATTERY_PATTERNS      if re.search(p, t)]
    intimacy_hits  = [p for p in FALSE_INTIMACY_PATTERNS if re.search(p, t)]
    scarcity_hits  = [p for p in SCARCITY_PATTERNS       if re.search(p, t)]

    total = len(flattery_hits) + len(intimacy_hits) + len(scarcity_hits)

    if total >= 3:
        matches.append(RuleMatch(
            rule_name   = 'Subtle manipulation — high signal',
            category    = 'phishing',
            severity    = 'HIGH',
            score       = 60,
            evidence    = f'Flattery:{len(flattery_hits)} Intimacy:{len(intimacy_hits)} Scarcity:{len(scarcity_hits)}',
            explanation = 'Message uses multiple subtle psychological manipulation tactics'
        ))
    elif total >= 1:
        matches.append(RuleMatch(
            rule_name   = 'Subtle manipulation — low signal',
            category    = 'phishing',
            severity    = 'LOW',
            score       = 20,
            evidence    = f'{total} subtle manipulation pattern(s) detected',
            explanation = 'Message contains subtle persuasion techniques'
        ))

    return matches

# =============================================================
# RULE 6 — OBFUSCATION DETECTION
# Catches: malware_suspicious_link, phishing
# Trigger: leet speak, invisible chars, suspicious encoding
# =============================================================

LEET_SPEAK_PATTERNS = [
    r'\b(v3r[i1]fy|s3cur[e3]|acc[o0]unt|cl[i1]ck|fr[e3]{2}|l[o0]g[i1]n)\b',
    r'\b(p[a4]ssw[o0]rd|[o0]tp|b[a4]nk|c[a4]rd|[e3]m[a4][i1]l)\b',
    r'[a-z][0-9][a-z][0-9]',
]

INVISIBLE_CHAR_PATTERNS = [
    r'[\u200b\u200c\u200d\ufeff\u00ad]',
    r'[\u2060\u180e\u2028\u2029]',
]

SUSPICIOUS_ENCODING = [
    r'[A-Za-z0-9+/]{30,}={0,2}',
    r'(?:%[0-9a-fA-F]{2}){5,}',
    r'(?:&#\d{2,5};){3,}',
]

SUSPICIOUS_URL_PATTERNS = [
    r'https?://[^\s]*[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}',
    r'https?://[^\s]*(login|verify|account|secure|update)[^\s]*\.(xyz|tk|ml|ga|cf|gq)',
    r'https?://[^\s]*@[^\s]*',
    r'\b(bit\.ly|tinyurl|t\.co|goo\.gl|ow\.ly|short\.io)/[^\s]+\b',
    r'https?://[^\s]{0,10}\.[a-z]{2,4}/[^\s]{20,}',
]

def rule_obfuscation(text: str) -> List[RuleMatch]:
    matches = []
    t = text.lower()

    leet_hits     = [p for p in LEET_SPEAK_PATTERNS    if re.search(p, t)]
    invisible     = [p for p in INVISIBLE_CHAR_PATTERNS if re.search(p, text)]
    encoding_hits = [p for p in SUSPICIOUS_ENCODING     if re.search(p, text)]
    url_hits      = [p for p in SUSPICIOUS_URL_PATTERNS if re.search(p, text)]

    if invisible:
        matches.append(RuleMatch(
            rule_name   = 'Obfuscation — invisible characters',
            category    = 'malware_suspicious_link',
            severity    = 'CRITICAL',
            score       = 90,
            evidence    = 'Invisible/zero-width characters detected in message',
            explanation = 'Message contains hidden characters used to bypass filters'
        ))
    if leet_hits:
        matches.append(RuleMatch(
            rule_name   = 'Obfuscation — leet speak',
            category    = 'phishing',
            severity    = 'HIGH',
            score       = 65,
            evidence    = f'{len(leet_hits)} leet-speak patterns found',
            explanation = 'Message uses character substitution to evade keyword detection'
        ))
    if url_hits:
        matches.append(RuleMatch(
            rule_name   = 'Obfuscation — suspicious URL',
            category    = 'malware_suspicious_link',
            severity    = 'HIGH',
            score       = 70,
            evidence    = f'{len(url_hits)} suspicious URL patterns',
            explanation = 'Message contains URLs with suspicious patterns typical of phishing'
        ))
    if encoding_hits:
        matches.append(RuleMatch(
            rule_name   = 'Obfuscation — suspicious encoding',
            category    = 'malware_suspicious_link',
            severity    = 'MEDIUM',
            score       = 45,
            evidence    = f'{len(encoding_hits)} encoding patterns',
            explanation = 'Message contains possibly encoded content to hide malicious payload'
        ))

    return matches

# =============================================================
# RULE 7 — MIXED SIGNAL DETECTION
# Catches: authority_impersonation, phishing
# Trigger: trust words + attack words in same sentence
# =============================================================

TRUST_WORDS = [
    r'\b(trusted|verified|official|secure|legitimate|authorized|certified)\b',
    r'\b(your (bank|provider|service|account) (has|is|will))\b',
    r'\b(we (have|are|want to) (notif|inform|alert|warn|update) you)\b',
]

ATTACK_COMBO_WORDS = [
    r'\b(suspend|block|terminat|lock|delet|restrict|limit).{0,20}(account|access|service)\b',
    r'\b(verify|confirm|update|validate).{0,20}(now|immediately|urgently|asap)\b',
    r'\b(click|tap|visit|open|download).{0,20}(link|here|below|button|attachment)\b',
]

def rule_mixed_signal(text: str) -> List[RuleMatch]:
    matches = []
    t = text.lower()

    trust_hits  = [p for p in TRUST_WORDS        if re.search(p, t)]
    attack_hits = [p for p in ATTACK_COMBO_WORDS if re.search(p, t)]

    if trust_hits and attack_hits:
        matches.append(RuleMatch(
            rule_name   = 'Mixed signal — trust + attack combo',
            category    = 'authority_impersonation',
            severity    = 'HIGH',
            score       = 70,
            evidence    = f'{len(trust_hits)} trust signals + {len(attack_hits)} attack signals',
            explanation = 'Message mixes trust-building language with attack patterns — classic social engineering'
        ))

    return matches

# =============================================================
# RULE 8 — SAFE SIGNAL DETECTION
# Reduces false positives for genuinely safe messages
# =============================================================

SAFE_PATTERNS = [
    r'\b(see you (at|tomorrow|later|soon)|meet (at|tomorrow|you))\b',
    r'\b(lunch|dinner|coffee|meeting) (at|tomorrow|today|on)\b',
    r'\b(happy (birthday|anniversary|new year|holiday))\b',
    r'\b(thank(s| you) (for|so much|very much))\b',
    r'\b(how are you|hope (you are|you\'re|this finds you))\b',
    r'\b(attached (is|are|please find)|please (review|find|see) (the|attached))\b',
    r'\b(as (discussed|agreed|requested|mentioned) (in|during|on|at))\b',
    r'\b(let me know (if|when|what|how))\b',
    r'\b(looking forward to|talk (soon|later|tomorrow))\b',
]

def rule_safe_signals(text: str) -> List[RuleMatch]:
    matches = []
    t = text.lower()

    safe_hits = [p for p in SAFE_PATTERNS if re.search(p, t)]

    if len(safe_hits) >= 2:
        matches.append(RuleMatch(
            rule_name   = 'Safe signal — genuine communication',
            category    = 'safe',
            severity    = 'LOW',
            score       = -30,
            evidence    = f'{len(safe_hits)} safe communication patterns',
            explanation = 'Message contains patterns typical of genuine human communication'
        ))

    return matches

# =============================================================
# RULE 9 — STANDALONE MALWARE / APP INSTALL DETECTION
# This runs SEPARATELY from context attack for extra coverage
# =============================================================

MALWARE_INSTALL_PATTERNS = [
    r'\b(install).{0,30}(app|application|software|apk)\b',
    r'\b(download).{0,30}(app|file|software|here|now)\b',
    r'\b(delivery failed|package failed|parcel failed)\b',
    r'\b(reschedule).{0,20}(delivery|shipment)\b',
    r'\b(attached app|install attached|click.*install)\b',
    r'\b(tap here|click here).{0,20}(install|download|update)\b',
]

SUSPICIOUS_LINK_PATTERNS = [
    r'https?://[^\s]*\.(xyz|tk|ml|ga|cf|gq|top|click|loan|work)[^\s]*',
    r'https?://[^\s]*[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}',
    r'\b(bit\.ly|tinyurl|t\.co|ow\.ly)/[^\s]+\b',
    r'https?://[^\s]*@[^\s]*',
]


def rule_malware_install(text: str) -> List[RuleMatch]:
    matches = []
    t = text.lower()

    install_hits = [p for p in MALWARE_INSTALL_PATTERNS    if re.search(p, t)]
    link_hits    = [p for p in SUSPICIOUS_LINK_PATTERNS    if re.search(p, text)]

    if install_hits:
        matches.append(RuleMatch(
            rule_name   = 'Malware install — app/software delivery scam',
            category    = 'malware_suspicious_link',
            severity    = 'HIGH',
            score       = 72,
            evidence    = f'{len(install_hits)} install/download patterns detected',
            explanation = 'Message attempts to trick user into installing potentially malicious software'
        ))

    if link_hits:
        matches.append(RuleMatch(
            rule_name   = 'Malware install — suspicious URL detected',
            category    = 'malware_suspicious_link',
            severity    = 'HIGH',
            score       = 70,
            evidence    = f'{len(link_hits)} suspicious URL patterns',
            explanation = 'Message contains URLs with suspicious TLD or IP-based links typical of malware delivery'
        ))

    return matches
    
# =============================================================
# MAIN RULE ENGINE — runs all 8 rules
# =============================================================

def run_rule_engine(text: str, ml_prediction: int, ml_confidence: float) -> RuleEngineResult:
    """
    Run all 8 rules on the input text.
    Combine with ML prediction to produce final verdict.

    Args:
        text           : original raw message text
        ml_prediction  : class predicted by ML model (0-6)
        ml_confidence  : ML model confidence 0.0-1.0

    Returns:
        RuleEngineResult with threat score, risk level, final category
    """

    result = RuleEngineResult()

    # ── Run all rules ──
    all_matches = []
    all_matches += rule_impersonation(text)
    all_matches += rule_credential_theft(text)
    all_matches += rule_urgency_escalation(text)
    all_matches += rule_context_attack(text)
    all_matches += rule_subtle_manipulation(text)
    all_matches += rule_obfuscation(text)
    all_matches += rule_mixed_signal(text)
    all_matches += rule_malware_install(text)
    all_matches += rule_safe_signals(text)

    result.triggered_rules = all_matches

    # ── Calculate rule threat score ──
    rule_score = sum(m.score for m in all_matches)
    rule_score = max(0, min(100, rule_score))

    # ── Combine ML confidence + rule score ──
    ml_score   = int(ml_confidence * 100) if ml_prediction != 0 else 0
    if all_matches:
        combined = int(ml_score * 0.5 + rule_score * 0.5)
    else:
        combined = ml_score

    result.threat_score = max(0, min(100, combined))

    # ── Determine risk level ──
    if result.threat_score >= 70:
        result.risk_level = 'CRITICAL'
    elif result.threat_score >= 50:
        result.risk_level = 'HIGH'
    elif result.threat_score >= 30:
        result.risk_level = 'MEDIUM'
    else:
        result.risk_level = 'LOW'

    # ── Determine final category ──
    # Priority: CRITICAL rule > ML prediction > MEDIUM rule
    critical_rules = [m for m in all_matches if m.severity == 'CRITICAL']
    high_rules     = [m for m in all_matches if m.severity == 'HIGH']
    safe_rules     = [m for m in all_matches if m.category == 'safe']

    CATEGORY_NAMES = [
        'safe', 'phishing', 'urgency_manipulation',
        'authority_impersonation', 'financial_scam',
        'malware_suspicious_link', 'credential_theft'
    ]

    ml_category = CATEGORY_NAMES[ml_prediction] if ml_prediction < len(CATEGORY_NAMES) else 'phishing'

    if critical_rules:
        result.final_category = critical_rules[0].category
        result.rule_override  = (result.final_category != ml_category)
    elif safe_rules and result.threat_score < 25:
        result.final_category = 'safe'
        result.rule_override  = (ml_prediction != 0)
    elif high_rules:
        result.final_category = high_rules[0].category
        result.rule_override  = (result.final_category != ml_category)
    else:
        result.final_category = ml_category
        result.rule_override  = False

    # ── Generate summary ──
    if not all_matches:
        result.summary = 'No rule violations detected'
    else:
        top = max(all_matches, key=lambda m: m.score)
        result.summary = f'Top rule: {top.rule_name} ({top.severity})'

    return result