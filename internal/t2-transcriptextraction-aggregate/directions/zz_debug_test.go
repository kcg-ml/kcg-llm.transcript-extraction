package directions

import "testing"

func TestDebugCases(t *testing.T) {
	for _, text := range []string{
		"https://arxiv.org/abs/2002.11887",
		">https://arxiv.org/pdf/2205.13147#:~:text=Matryoshka",
		"3. Replicate paper. On rate encoding limit for sparse autoencoder of activations",
	} {
		t.Logf("%-70q paste=%v listAsk=%v", text, paperAskPastePattern.MatchString(text), paperAskListAskPattern.MatchString(text))
	}
}
