import Foundation

public struct ReleaseAsset: Decodable, Equatable, Sendable {
    public let name: String
    public let browserDownloadURL: URL

    enum CodingKeys: String, CodingKey {
        case name
        case browserDownloadURL = "browser_download_url"
    }

    public init(name: String, browserDownloadURL: URL) {
        self.name = name
        self.browserDownloadURL = browserDownloadURL
    }
}

public struct Release: Decodable, Equatable, Sendable {
    public let tagName: String
    public let htmlURL: URL
    public let assets: [ReleaseAsset]
    /// A beta: only offered to people who chose to receive betas. GitHub's releases/latest never returns one.
    public let prerelease: Bool
    public let draft: Bool

    enum CodingKeys: String, CodingKey {
        case tagName = "tag_name"
        case htmlURL = "html_url"
        case assets
        case prerelease
        case draft
    }

    public init(tagName: String, htmlURL: URL, assets: [ReleaseAsset], prerelease: Bool = false, draft: Bool = false) {
        self.tagName = tagName
        self.htmlURL = htmlURL
        self.assets = assets
        self.prerelease = prerelease
        self.draft = draft
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        tagName = try container.decode(String.self, forKey: .tagName)
        htmlURL = try container.decode(URL.self, forKey: .htmlURL)
        assets = try container.decode([ReleaseAsset].self, forKey: .assets)
        prerelease = try container.decodeIfPresent(Bool.self, forKey: .prerelease) ?? false
        draft = try container.decodeIfPresent(Bool.self, forKey: .draft) ?? false
    }
}

public enum UpdateDecision: Equatable, Sendable {
    case upToDate
    /// A newer release with a signed payload: download `zip` and verify it against `signature`.
    case available(version: String, zip: URL, signature: URL)
    /// A newer release without a payload (it needs a new app download).
    case needsNewApp(version: String, releasePage: URL)
}

public enum UpdatePlanner {
    public static func payloadAssetName(version: String) -> String { "Reco.Trainer.Payload.\(version).zip" }

    /// `allowFileURLs` is only for local update tests (RECO_UPDATE_FEED); releases from GitHub must use https.
    public static func decide(release: Release, installedVersion: String, allowFileURLs: Bool = false) -> UpdateDecision {
        let version = normalizedVersion(release.tagName)
        guard isNewerVersion(version, than: installedVersion) else { return .upToDate }
        let zipName = payloadAssetName(version: version)
        guard
            let zip = release.assets.first(where: { $0.name == zipName }),
            let signature = release.assets.first(where: { $0.name == zipName + ".sig" }),
            isAllowed(zip.browserDownloadURL, allowFileURLs: allowFileURLs),
            isAllowed(signature.browserDownloadURL, allowFileURLs: allowFileURLs)
        else { return .needsNewApp(version: version, releasePage: release.htmlURL) }
        return .available(version: version, zip: zip.browserDownloadURL, signature: signature.browserDownloadURL)
    }

    static func isAllowed(_ url: URL, allowFileURLs: Bool) -> Bool {
        url.scheme == "https" || (allowFileURLs && url.isFileURL)
    }

    // MARK: Beta channel

    /// The release for this channel: the highest version, betas only when `includeBeta`. A stable release numbered
    /// higher than the newest beta wins, which is how beta users come back to stable.
    public static func choose(from releases: [Release], includeBeta: Bool) -> Release? {
        releases
            .filter { !$0.draft && (includeBeta || !$0.prerelease) }
            .max { isNewerVersion(normalizedVersion($1.tagName), than: normalizedVersion($0.tagName)) }
    }

    /// True when `installedVersion` is newer than the last beta that was installed: a stable version has
    /// overtaken it, so the beta is over and the switch goes off.
    public static func betaIsOver(installedVersion: String, lastBeta: String?) -> Bool {
        guard let lastBeta else { return false }
        return isNewerVersion(installedVersion, than: lastBeta)
    }
}
