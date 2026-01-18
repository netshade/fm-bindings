// FoundationModelsFFI.swift
// C FFI wrapper around Apple's FoundationModels framework
// Requires: macOS 26+ or iOS 26+ with Apple Intelligence enabled

import Foundation
import FoundationModels

// MARK: - Availability

@_cdecl("fm_check_availability")
public func fm_check_availability() -> Bool {
    if #available(macOS 26.0, iOS 26.0, *) {
        return SystemLanguageModel.default.availability == .available
    }
    return false
}

// MARK: - Session Lifecycle

@_cdecl("fm_create_session")
public func fm_create_session(
    instructions: UnsafePointer<CChar>?
) -> UnsafeMutableRawPointer? {
    guard #available(macOS 26.0, iOS 26.0, *) else {
        return nil
    }

    let session: LanguageModelSession

    if let instructions = instructions {
        let instructionsStr = String(cString: instructions)
        session = LanguageModelSession(instructions: instructionsStr)
    } else {
        session = LanguageModelSession()
    }

    return Unmanaged.passRetained(session).toOpaque()
}

@_cdecl("fm_create_session_from_transcript")
public func fm_create_session_from_transcript(
    transcriptJson: UnsafePointer<CChar>
) -> UnsafeMutableRawPointer? {
    guard #available(macOS 26.0, iOS 26.0, *) else {
        return nil
    }

    let jsonStr = String(cString: transcriptJson)

    guard let jsonData = jsonStr.data(using: .utf8),
        let transcript = try? JSONDecoder().decode(Transcript.self, from: jsonData)
    else {
        return nil
    }

    let session = LanguageModelSession(transcript: transcript)
    return Unmanaged.passRetained(session).toOpaque()
}

@_cdecl("fm_destroy_session")
public func fm_destroy_session(sessionPtr: UnsafeMutableRawPointer) {
    // If we have a valid sessionPtr, fm_create_session already verified availability.
    guard #available(macOS 26.0, iOS 26.0, *) else {
        preconditionFailure("fm_destroy_session called on unsupported OS - this indicates a bug")
    }

    Unmanaged<LanguageModelSession>.fromOpaque(sessionPtr).release()
}

// MARK: - Transcript

@_cdecl("fm_get_transcript_json")
public func fm_get_transcript_json(
    sessionPtr: UnsafeMutableRawPointer
) -> UnsafeMutablePointer<CChar>? {
    // If we have a valid sessionPtr, fm_create_session already verified availability.
    guard #available(macOS 26.0, iOS 26.0, *) else {
        preconditionFailure(
            "fm_get_transcript_json called on unsupported OS - this indicates a bug")
    }

    let session = Unmanaged<LanguageModelSession>.fromOpaque(sessionPtr).takeUnretainedValue()

    guard let jsonData = try? JSONEncoder().encode(session.transcript),
        let jsonString = String(data: jsonData, encoding: .utf8)
    else {
        return nil
    }

    return strdup(jsonString)
}

@_cdecl("fm_free_string")
public func fm_free_string(ptr: UnsafeMutablePointer<CChar>?) {
    free(ptr)
}

// MARK: - Task Management for Cancellation

/// Thread-safe storage for active streaming tasks
private final class TaskManager: @unchecked Sendable {
    static let shared = TaskManager()

    private var tasks: [UnsafeMutableRawPointer: Task<Void, Never>] = [:]
    private let lock = NSLock()

    private init() {}

    func store(_ task: Task<Void, Never>, for session: UnsafeMutableRawPointer) {
        lock.lock()
        defer { lock.unlock() }
        tasks[session] = task
    }

    func remove(for session: UnsafeMutableRawPointer) {
        lock.lock()
        defer { lock.unlock() }
        tasks.removeValue(forKey: session)
    }

    func cancel(for session: UnsafeMutableRawPointer) {
        lock.lock()
        let task = tasks[session]
        lock.unlock()

        task?.cancel()
    }
}

// MARK: - Response Generation

@_cdecl("fm_session_response")
public func fm_session_response(
    sessionPtr: UnsafeMutableRawPointer,
    prompt: UnsafePointer<CChar>,
    userData: UnsafeMutableRawPointer,
    onChunk: @convention(c) (UnsafePointer<CChar>?, UnsafeMutableRawPointer?) -> Void,
    onDone: @convention(c) (UnsafeMutableRawPointer?) -> Void,
    onError: @convention(c) (UnsafePointer<CChar>?, UnsafeMutableRawPointer?) -> Void
) {
    // #available is required by the compiler to access FoundationModels APIs.
    // If we have a valid sessionPtr, fm_create_session already verified availability,
    // so this branch should never execute in correct usage.
    guard #available(macOS 26.0, iOS 26.0, *) else {
        preconditionFailure("fm_session_response called on unsupported OS - this indicates a bug")
    }

    let session = Unmanaged<LanguageModelSession>.fromOpaque(sessionPtr).takeUnretainedValue()
    let promptStr = String(cString: prompt)

    let task = Task {
        do {
            let response = try await session.respond(to: promptStr)

            // Check cancellation before sending response
            if Task.isCancelled {
                onDone(userData)
                return
            }

            // Send the complete response as a single chunk
            response.content.withCString { onChunk($0, userData) }
            onDone(userData)
        } catch {
            if !Task.isCancelled {
                error.localizedDescription.withCString { onError($0, userData) }
            } else {
                onDone(userData)
            }
        }

        TaskManager.shared.remove(for: sessionPtr)
    }

    TaskManager.shared.store(task, for: sessionPtr)
}

@_cdecl("fm_session_stream")
public func fm_session_stream(
    sessionPtr: UnsafeMutableRawPointer,
    prompt: UnsafePointer<CChar>,
    userData: UnsafeMutableRawPointer,
    onChunk: @convention(c) (UnsafePointer<CChar>?, UnsafeMutableRawPointer?) -> Void,
    onDone: @convention(c) (UnsafeMutableRawPointer?) -> Void,
    onError: @convention(c) (UnsafePointer<CChar>?, UnsafeMutableRawPointer?) -> Void
) {
    // #available is required by the compiler to access FoundationModels APIs.
    // If we have a valid sessionPtr, fm_create_session already verified availability,
    // so this branch should never execute in correct usage.
    guard #available(macOS 26.0, iOS 26.0, *) else {
        preconditionFailure("fm_session_stream called on unsupported OS - this indicates a bug")
    }

    let session = Unmanaged<LanguageModelSession>.fromOpaque(sessionPtr).takeUnretainedValue()
    let promptStr = String(cString: prompt)

    let task = Task {
        do {
            let stream = session.streamResponse(to: promptStr)

            var previousContent = ""
            for try await partialResponse in stream {
                // Check for cancellation at each iteration
                if Task.isCancelled {
                    break
                }

                // Calculate the delta (new content since last chunk)
                let currentContent = partialResponse.content
                if currentContent.count > previousContent.count {
                    let delta = String(currentContent.dropFirst(previousContent.count))
                    delta.withCString { onChunk($0, userData) }
                    previousContent = currentContent
                }
            }

            onDone(userData)
        } catch {
            // Don't report error if we were cancelled
            if !Task.isCancelled {
                error.localizedDescription.withCString { onError($0, userData) }
            } else {
                onDone(userData)
            }
        }

        TaskManager.shared.remove(for: sessionPtr)
    }

    TaskManager.shared.store(task, for: sessionPtr)
}

@_cdecl("fm_session_cancel_stream")
public func fm_session_cancel_stream(sessionPtr: UnsafeMutableRawPointer) {
    TaskManager.shared.cancel(for: sessionPtr)
}

// MARK: - Tool Support

/// Error type for Rust tool failures
private struct RustToolError: Error, LocalizedError {
    let message: String

    var errorDescription: String? { message }
}

/// Dynamic tool that bridges to Rust callbacks
///
/// Uses a single optional string argument. The tool's description should
/// explain what argument is expected (if any).
///
/// Limitations:
/// - The on-device model has a limited context window; avoid registering many tools
/// - Keep tool descriptions concise to preserve context space
@available(macOS 26.0, iOS 26.0, *)
private final class RustTool: Tool, @unchecked Sendable {
    typealias Output = String

    let name: String
    let description: String

    private let toolIndex: Int
    private let callbackPtr: UnsafeMutableRawPointer
    private let userData: UnsafeMutableRawPointer

    /// Single optional string argument for the tool
    @Generable
    struct Arguments {
        @Guide(description: "The argument value for this tool, if required")
        var argument: String?
    }

    init(
        name: String,
        description: String,
        toolIndex: Int,
        callbackPtr: UnsafeMutableRawPointer,
        userData: UnsafeMutableRawPointer
    ) {
        self.name = name
        self.description = description
        self.toolIndex = toolIndex
        self.callbackPtr = callbackPtr
        self.userData = userData
    }

    func call(arguments: Arguments) async throws -> String {
        // Cast the callback pointer to the correct function type
        typealias CallbackType = @convention(c) (
            UnsafeMutableRawPointer,
            Int,
            UnsafePointer<CChar>?,
            UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>
        ) -> UnsafeMutablePointer<CChar>?

        let callback = unsafeBitCast(callbackPtr, to: CallbackType.self)

        var errorPtr: UnsafeMutablePointer<CChar>? = nil

        let resultPtr: UnsafeMutablePointer<CChar>?
        if let arg = arguments.argument {
            resultPtr = arg.withCString { argPtr in
                callback(userData, toolIndex, argPtr, &errorPtr)
            }
        } else {
            resultPtr = callback(userData, toolIndex, nil, &errorPtr)
        }

        // Check for error
        if let errorPtr = errorPtr {
            let errorMessage = String(cString: errorPtr)
            free(errorPtr)
            throw RustToolError(message: errorMessage)
        }

        // Check for result
        guard let resultPtr = resultPtr else {
            throw RustToolError(message: "Tool returned nil without error")
        }

        let result = String(cString: resultPtr)
        free(resultPtr)
        return result
    }
}

/// Tool definition parsed from tab-delimited format
private struct ParsedToolDefinition {
    let name: String
    let description: String
}

/// Parse tool definitions from tab-delimited format: "name\tdescription\n..."
private func parseToolDefinitions(_ input: String) -> [ParsedToolDefinition] {
    return input.split(separator: "\n").compactMap { line in
        let parts = line.split(separator: "\t", maxSplits: 1)
        guard parts.count == 2 else { return nil }
        return ParsedToolDefinition(
            name: String(parts[0]),
            description: String(parts[1])
        )
    }
}

/// Create a session with tools
///
/// - Parameters:
///   - instructions: Optional system instructions (null-terminated C string)
///   - toolDefinitions: Tab-delimited tool definitions (name\tdescription per line)
///   - toolCallback: C function pointer for tool invocation
///   - userData: Opaque pointer passed to callback (typically Rust ToolRegistry)
/// - Returns: Session pointer or nil on failure
@_cdecl("fm_create_session_with_tools")
public func fm_create_session_with_tools(
    instructions: UnsafePointer<CChar>?,
    toolDefinitions: UnsafePointer<CChar>,
    toolCallback: UnsafeMutableRawPointer,
    userData: UnsafeMutableRawPointer
) -> UnsafeMutableRawPointer? {
    guard #available(macOS 26.0, iOS 26.0, *) else {
        return nil
    }

    // Parse tool definitions from tab-delimited format
    let definitionsStr = String(cString: toolDefinitions)
    let definitions = parseToolDefinitions(definitionsStr)

    if definitions.isEmpty {
        return nil
    }

    // Create RustTool wrappers
    let tools: [any Tool] = definitions.enumerated().map { index, def in
        RustTool(
            name: def.name,
            description: def.description,
            toolIndex: index,
            callbackPtr: toolCallback,
            userData: userData
        )
    }

    // Create session with tools
    let session: LanguageModelSession
    if let instructions = instructions {
        let instructionsStr = String(cString: instructions)
        session = LanguageModelSession(tools: tools, instructions: instructionsStr)
    } else {
        session = LanguageModelSession(tools: tools)
    }

    return Unmanaged.passRetained(session).toOpaque()
}
