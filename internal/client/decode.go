package client

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand"
	"mime"
	"net/http"
	"runtime"
	"sync"
	"time"

	"batched-benchmark/internal/workload"
)

const LastTokenID = 1000

// DecodeResult records one HTTP attempt and its token-bearing SSE events.
type DecodeResult struct {
	Status     int           `json:"http_status"`
	Failure    string        `json:"error,omitempty"`
	Start      time.Duration `json:"start_ns"`
	End        time.Duration `json:"end_ns"`
	EventCount int           `json:"events"`
	Events     []Event       `json:"-"`
}

func receive(client *http.Client, req *http.Request, origin time.Time, c workload.Case, r *DecodeResult) error {
	r.Start = time.Since(origin)
	resp, err := client.Do(req)
	if err != nil {
		return transportError(err)
	}
	defer resp.Body.Close()
	r.Status = resp.StatusCode
	if r.Status != http.StatusOK {
		return fmt.Errorf("HTTP %d", r.Status)
	}
	kind, _, _ := mime.ParseMediaType(resp.Header.Get("Content-Type"))
	if kind != "text/event-stream" {
		return errors.New("expected text/event-stream")
	}
	return readStream(resp.Body, origin, c, r)
}

// Serialize before the burst. Reuse one prompt buffer per worker even at high C.
func (t Target) decodeRequests(c workload.Case) ([]*http.Request, error) {
	requests := make([]*http.Request, c.Concurrency)
	workers := min(c.Concurrency, runtime.GOMAXPROCS(0), 24)
	errs := make([]error, workers)
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := range workers {
		go func() {
			defer wg.Done()
			ids := make([]int, c.Prompt)
			for i := w; i < len(requests); i += workers {
				seed := int64(c.ID)*1000000 + int64(i+1)
				rng := rand.New(rand.NewSource(seed))
				ids[0] = 1000 + int(seed%31000)
				for j := 1; j < len(ids)-1; j++ {
					ids[j] = 1000 + rng.Intn(31000)
				}
				ids[len(ids)-1] = LastTokenID
				req, err := t.newPost(context.Background(), map[string]any{
					"prompt": ids, "max_tokens": c.Output,
					"ignore_eos": true, "stream": true, "return_token_ids": true,
				})
				if err != nil {
					errs[w] = err
					return
				}
				req.Header.Set("Accept", "text/event-stream")
				requests[i] = req
			}
		}()
	}
	wg.Wait()
	return requests, errors.Join(errs...)
}

// Decode launches one burst of C streams without replenishing completed requests.
func (t Target) Decode(c workload.Case) ([]DecodeResult, error) {
	requests, err := t.decodeRequests(c)
	if err != nil {
		return nil, err
	}
	client := newClient(c.Concurrency)
	defer client.CloseIdleConnections()
	results := make([]DecodeResult, c.Concurrency)
	start := make(chan struct{})
	var wg sync.WaitGroup
	wg.Add(len(results))
	origin := time.Now()
	for i, req := range requests {
		go func() {
			defer wg.Done()
			r := &results[i]
			<-start
			if err := receive(client, req, origin, c, r); err != nil {
				r.Failure = err.Error()
			}
			r.End = time.Since(origin)
			r.EventCount = len(r.Events)
		}()
	}
	close(start)
	wg.Wait()
	return results, nil
}

type frame struct {
	Choices []struct {
		Index        int    `json:"index"`
		IDs          []int  `json:"token_ids"`
		Text         string `json:"text"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Error json.RawMessage `json:"error"`
}

// Event records a monotonic receive time and cumulative token count.
type Event struct {
	At    time.Duration
	Total int
}

// Preserve SSE frame boundaries across HTTP reads. Only token-bearing frames
// determine the overlap window.
func readStream(body io.Reader, origin time.Time, c workload.Case, r *DecodeResult) error {
	const maxLineMiB = 16
	scan := bufio.NewScanner(body)
	scan.Buffer(make([]byte, 4096), maxLineMiB<<20)
	data := make([]byte, 0, 512)
	total := 0
	for scan.Scan() {
		line := scan.Bytes()
		if len(line) > 0 {
			field, value, _ := bytes.Cut(line, []byte(":"))
			switch string(field) {
			case "", "event", "id", "retry":
			case "data":
				if len(data) > 0 {
					data = append(data, '\n')
				}
				data = append(data, bytes.TrimPrefix(value, []byte(" "))...)
			default:
				return errors.New("unsupported SSE field")
			}
			continue
		}
		if len(data) == 0 {
			continue
		}
		at := time.Since(origin)
		if bytes.Equal(data, []byte("[DONE]")) {
			if total != c.Output {
				return fmt.Errorf("wrong output length (got %d, expected %d)", total, c.Output)
			}
			// Finish the HTTP response without extending the token window.
			if _, err := io.Copy(io.Discard, body); err != nil {
				return transportError(err)
			}
			return nil
		}
		var f frame
		if err := json.Unmarshal(data, &f); err != nil {
			return fmt.Errorf("invalid SSE JSON: %w", err)
		}
		data = data[:0]
		if len(f.Error) > 0 && string(f.Error) != "null" {
			return errors.New("server error frame")
		}
		if len(f.Choices) == 0 && f.Choices != nil {
			continue // Optional metadata, no generated IDs.
		}
		if len(f.Choices) != 1 || f.Choices[0].Index != 0 {
			return errors.New("expected one choice at index 0")
		}
		choice := f.Choices[0]
		if choice.IDs == nil {
			if total == c.Output && choice.Text == "" && (choice.FinishReason == "length" || choice.FinishReason == "stop") {
				continue
			}
			return errors.New("missing token_ids")
		}
		if n := len(choice.IDs); n > 0 {
			total += n
			if total > c.Output {
				return errors.New("more token IDs than requested")
			}
			r.Events = append(r.Events, Event{at, total})
		}
	}
	if err := scan.Err(); err != nil {
		if errors.Is(err, bufio.ErrTooLong) {
			return fmt.Errorf("SSE line exceeds %d MiB: %w", maxLineMiB, bufio.ErrTooLong)
		}
		return transportError(err)
	}
	return errors.New("truncated SSE stream, missing [DONE]")
}
