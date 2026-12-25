package client

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"os"
	"strings"
	"syscall"
	"time"
)

type Target struct {
	endpoint string
	model    string
	headers  http.Header
}

func NewTarget(endpoint, model string, headers []string) (Target, error) {
	t := Target{endpoint: endpoint, model: model, headers: make(http.Header)}
	for _, line := range headers {
		name, value, ok := strings.Cut(line, ":")
		name = strings.TrimSpace(name)
		if !ok || name == "" || strings.ContainsAny(name, " \t") || strings.ContainsAny(line, "\r\n") {
			return Target{}, errors.New("expected -header 'Name: value'")
		}
		t.headers.Add(name, strings.TrimSpace(value))
	}
	t.headers.Set("Content-Type", "application/json")
	_, err := t.newPost(context.Background(), map[string]any{})
	return t, err
}

func (t Target) newPost(ctx context.Context, body map[string]any) (*http.Request, error) {
	if t.model != "" {
		body["model"] = t.model
	}
	data, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, t.endpoint, bytes.NewReader(data))
	if err != nil || req.URL.Hostname() == "" || (req.URL.Scheme != "http" && req.URL.Scheme != "https") {
		return nil, errors.New("expected an HTTP(S) endpoint with a host")
	}
	req.Header = t.headers.Clone()
	req.GetBody = nil // A stale connection must not replay a measured POST.
	return req, nil
}

// Only report known causes. URL, network and TLS errors can contain addresses.
func transportError(err error) error {
	var errno syscall.Errno
	var dns *net.DNSError
	var cert *tls.CertificateVerificationError
	var record tls.RecordHeaderError
	switch {
	case errors.Is(err, context.Canceled):
		return context.Canceled
	case os.IsTimeout(err), errors.Is(err, context.DeadlineExceeded):
		return errors.New("HTTP timeout")
	case errors.As(err, &dns):
		return errors.New("DNS lookup failed")
	case errors.As(err, &cert):
		return errors.New("TLS certificate verification failed")
	case errors.Is(err, http.ErrSchemeMismatch):
		return http.ErrSchemeMismatch
	case errors.As(err, &record):
		return errors.New("invalid TLS record")
	case errors.As(err, &errno):
		return errno
	case errors.Is(err, io.ErrUnexpectedEOF):
		return io.ErrUnexpectedEOF
	case errors.Is(err, io.EOF):
		return io.EOF
	default:
		return errors.New("HTTP transport error")
	}
}

// Each HTTP/1 connection has an independent read deadline, without imposing
// a total generation timeout.
type timedConn struct {
	net.Conn
	timeout time.Duration
}

func (c timedConn) Read(p []byte) (int, error) {
	if err := c.SetReadDeadline(time.Now().Add(c.timeout)); err != nil {
		return 0, err
	}
	return c.Conn.Read(p)
}

func newClient(concurrency int) *http.Client {
	const timeout = time.Hour
	dialer := &net.Dialer{Timeout: timeout, KeepAlive: 30 * time.Second}
	tr := &http.Transport{
		DialContext: func(ctx context.Context, network, address string) (net.Conn, error) {
			conn, err := dialer.DialContext(ctx, network, address)
			if err != nil {
				return nil, err
			}
			return timedConn{conn, timeout}, nil
		},
		TLSHandshakeTimeout: timeout, ResponseHeaderTimeout: timeout,
		MaxConnsPerHost: concurrency, MaxIdleConns: concurrency, MaxIdleConnsPerHost: concurrency,
		IdleConnTimeout: timeout, DisableCompression: true,
	}
	return &http.Client{Transport: tr, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
}
