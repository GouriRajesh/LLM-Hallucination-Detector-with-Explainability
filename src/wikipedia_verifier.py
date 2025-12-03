"""
Wikipedia-based Fact Verification
Provides external fact-checking using Wikipedia content
"""

import wikipedia
import re
from typing import Dict, Optional


class WikipediaVerifier:
    """
    Verify claims against Wikipedia content.
    """
    
    def __init__(self):
        """Initialize Wikipedia verifier."""
        # Set language (default English)
        wikipedia.set_lang("en")
    
    def verify_claim(self, claim: str, query_term: Optional[str] = None) -> Dict:
        """
        Verify a claim against Wikipedia.
        
        Args:
            claim: The claim to verify (e.g., "Paris is the capital of France")
            query_term: Optional search term (e.g., "France capital")
        
        Returns:
            Dictionary with verification results:
            - verified: True/False/None (True=supported, False=contradicted, None=unknown)
            - confidence: 0.0-1.0 confidence score
            - source: Wikipedia URL if found
            - evidence: Supporting or contradicting evidence text
            - method: How verification was performed
        """
        try:
            # Extract key terms if no query provided
            if not query_term:
                query_term = self._extract_query_terms(claim)
            
            # Search Wikipedia
            search_results = wikipedia.search(query_term, results=3)
            
            if not search_results:
                return {
                    'verified': None,
                    'confidence': 0.0,
                    'source': None,
                    'evidence': 'No Wikipedia articles found',
                    'method': 'no_results'
                }
            
            # Get the top result
            page = wikipedia.page(search_results[0], auto_suggest=False)
            
            # Verify claim against page content
            return self._verify_against_page(claim, page)
        
        except wikipedia.exceptions.DisambiguationError as e:
            # Multiple pages found - try first option
            try:
                page = wikipedia.page(e.options[0], auto_suggest=False)
                return self._verify_against_page(claim, page)
            except:
                return {
                    'verified': None,
                    'confidence': 0.0,
                    'source': None,
                    'evidence': 'Ambiguous query - multiple possible topics',
                    'method': 'disambiguation_error'
                }
        
        except wikipedia.exceptions.PageError:
            return {
                'verified': False,
                'confidence': 0.6,
                'source': None,
                'evidence': 'No Wikipedia page found for this topic',
                'method': 'page_not_found'
            }
        
        except Exception as e:
            return {
                'verified': None,
                'confidence': 0.0,
                'source': None,
                'evidence': f'Error during verification: {str(e)}',
                'method': 'error'
            }
    
    def _extract_query_terms(self, claim: str) -> str:
        """
        Extract key terms from claim for Wikipedia search.
        
        Args:
            claim: The claim text
        
        Returns:
            Query string for Wikipedia search
        """
        # Remove common words and extract important terms
        stopwords = {'is', 'are', 'was', 'were', 'the', 'a', 'an', 'of', 'in', 'to', 'for', 'and', 'or'}
        words = claim.split()
        
        # Keep capitalized words and longer words
        important_words = [
            w for w in words 
            if (w[0].isupper() or len(w) > 4) and w.lower() not in stopwords
        ]
        
        # Fallback: use all words except stopwords
        if not important_words:
            important_words = [w for w in words if w.lower() not in stopwords]
        
        # Limit query length
        query = ' '.join(important_words[:5])
        return query if query else claim[:50]
    
    def _verify_against_page(self, claim: str, page) -> Dict:
        """
        Verify claim against Wikipedia page content.
        
        Args:
            claim: The claim to verify
            page: Wikipedia page object
        
        Returns:
            Verification result dictionary
        """
        summary = page.summary.lower()
        claim_lower = claim.lower()
        
        # Method 1: Direct substring match
        if claim_lower in summary:
            return {
                'verified': True,
                'confidence': 0.9,
                'source': page.url,
                'evidence': self._extract_evidence(summary, claim_lower),
                'method': 'direct_match'
            }
        
        # Method 2: Term overlap analysis
        claim_terms = set(re.findall(r'\b\w+\b', claim_lower))
        summary_terms = set(re.findall(r'\b\w+\b', summary))
        
        # Remove very common words
        common_words = {'the', 'is', 'are', 'was', 'were', 'a', 'an', 'of', 'in', 'to', 'for', 'and', 'or', 'but'}
        claim_terms -= common_words
        
        if not claim_terms:
            return {
                'verified': None,
                'confidence': 0.0,
                'source': page.url,
                'evidence': 'Cannot analyze claim - too generic',
                'method': 'too_generic'
            }
        
        overlap = claim_terms.intersection(summary_terms)
        overlap_ratio = len(overlap) / len(claim_terms)
        
        # High overlap suggests claim is supported
        if overlap_ratio > 0.7:
            return {
                'verified': True,
                'confidence': min(overlap_ratio, 0.85),
                'source': page.url,
                'evidence': page.summary[:300] + '...',
                'method': 'term_overlap'
            }
        # Low overlap suggests contradiction or irrelevance
        elif overlap_ratio < 0.3:
            return {
                'verified': False,
                'confidence': 0.7,
                'source': page.url,
                'evidence': f"Claim doesn't match Wikipedia content (only {overlap_ratio:.0%} term overlap)",
                'method': 'low_overlap'
            }
        # Medium overlap is uncertain
        else:
            return {
                'verified': None,
                'confidence': 0.5,
                'source': page.url,
                'evidence': f"Unclear verification (moderate term overlap: {overlap_ratio:.0%})",
                'method': 'uncertain'
            }
    
    def _extract_evidence(self, text: str, claim: str, context_chars: int = 150) -> str:
        """
        Extract relevant evidence snippet from text.
        
        Args:
            text: Full text to search
            claim: Claim to find
            context_chars: Characters of context to include
        
        Returns:
            Evidence snippet
        """
        claim_pos = text.find(claim)
        if claim_pos == -1:
            return text[:300] + '...'
        
        start = max(0, claim_pos - context_chars)
        end = min(len(text), claim_pos + len(claim) + context_chars)
        
        snippet = text[start:end]
        if start > 0:
            snippet = '...' + snippet
        if end < len(text):
            snippet = snippet + '...'
        
        return snippet


def verify_with_wikipedia(claim: str, query_term: Optional[str] = None) -> Dict:
    """
    Convenience function to verify a claim with Wikipedia.
    
    Args:
        claim: The claim to verify
        query_term: Optional search term
    
    Returns:
        Verification result dictionary
    """
    verifier = WikipediaVerifier()
    return verifier.verify_claim(claim, query_term)
